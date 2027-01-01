"""Stage DVC `train` — Entraînement du classifieur + tracking MLflow.

Lit  : data/processed/{X,y}_train.npy (re-split en train/val en interne)
Écrit: data/models/classification.keras  +  outputs/metrics.json
"""
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import mlflow
import mlflow.keras
import numpy as np
import tensorflow as tf
import yaml
from dotenv import load_dotenv
from sklearn.utils.class_weight import compute_class_weight
from tqdm.keras import TqdmCallback

TRAINER_ROOT = Path(__file__).parent.parent
REPO_ROOT = TRAINER_ROOT.parent
sys.path.insert(0, str(TRAINER_ROOT / "src"))

# En local (hors Docker), MLFLOW_TRACKING_URI="http://mlflow:5000" (params.yaml)
# ne se résout pas — .env fournit l'override http://localhost:5000. load_dotenv()
# ne touche pas les variables déjà définies dans l'environnement (donc sans effet
# en conteneur, où docker-compose fixe MLFLOW_TRACKING_URI directement).
load_dotenv(REPO_ROOT / ".env")

from ds_covid.augmentation import make_batch_augmenter  # noqa: E402
from ds_covid.checkpointing import (  # noqa: E402
    CheckpointStore,
    compute_fingerprint,
    fit_resumable,
)
from ds_covid.data import MemmapSequence  # noqa: E402
from ds_covid.mlflow_utils import (  # noqa: E402
    DualMlflowRun,
    MlflowEpochLogger,
    build_final_metrics,
    collect_run_tags,
    flatten_params,
)
from ds_covid.models import (  # noqa: E402
    CNN,
    INCEPTION_V3,
    build_cnn,
    build_inception,
    compile_classifier,
    set_base_trainable,
)
from ds_covid.normalization import to_classifier_input  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    PROCESSED_DIR,
)
from ds_covid.splitting import split_by_source  # noqa: E402

PROCESSED = PROCESSED_DIR
METRICS_FILE = OUTPUTS_DIR / "metrics.json"

# Tout ce qui, modifié, rend un checkpoint inutilisable
SOURCE_DIR = TRAINER_ROOT / "src" / "ds_covid"
CHECKPOINT_INPUTS = [
    PROCESSED / "X_train.npy", PROCESSED / "y_train.npy", PROCESSED / "ids_train.npy",
    Path(__file__), SOURCE_DIR / "models.py", SOURCE_DIR / "data.py",
    SOURCE_DIR / "normalization.py", SOURCE_DIR / "splitting.py", SOURCE_DIR / "augmentation.py",
]


def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


class Phase(NamedTuple):
    """One call to fit(): the pretrained classifier needs two of them."""

    name: str
    epochs: int
    learning_rate: float
    train_base: bool = True


def build_classifier(tp: dict, input_shape: tuple) -> tuple[tf.keras.Model, tf.keras.Model | None, list[Phase]]:
    """Return the model, its pretrained part (None for the CNN) and its training phases."""
    if tp["architecture"] == CNN:
        model = build_cnn(input_shape=input_shape, num_classes=4, learning_rate=tp["learning_rate"])
        return model, None, [Phase("train", tp["epochs"], tp["learning_rate"])]
    if tp["architecture"] == INCEPTION_V3:
        pre = tp["pretrained"]
        model, base = build_inception(input_shape=input_shape, num_classes=4, weights=pre["weights"])
        return model, base, [
            Phase("head", pre["head_epochs"], pre["head_lr"], train_base=False),
            Phase("fine_tune", tp["epochs"], pre["fine_tune_lr"]),
        ]
    raise ValueError(f"train.architecture inconnue : {tp['architecture']}")


def fit_phases(
    model: tf.keras.Model, base: tf.keras.Model | None, phases: list[Phase],
    train_seq: MemmapSequence, val_seq: MemmapSequence, store: CheckpointStore,
    make_callbacks: Callable[[int], list],
) -> int:
    """Run the phases in order, without those a checkpoint has already passed. Returns the epochs run."""
    epochs_run = 0
    for i, phase in enumerate(phases):
        if any(store.in_phase(later.name) for later in phases[i + 1:]):
            epochs_run = store.meta["extra"]["epochs_before"]
            continue
        if base is not None:
            set_base_trainable(base, phase.train_base)
            compile_classifier(model, phase.learning_rate)
        print(f"[INFO] Phase {phase.name} : jusqu'à {phase.epochs} epochs", flush=True)
        epochs_run += fit_resumable(
            model, train_seq, val_seq, phase.epochs, make_callbacks(epochs_run), store,
            phase=phase.name, extra={"epochs_before": epochs_run},
        )
    return epochs_run


def main() -> None:
    p       = load_params()
    tp      = p["train"]
    mlp     = p["mlflow"]
    prep    = p["preprocess"]
    img_h, img_w = prep["img_size"]

    # Poids initiaux, dropout et ordre des images. Sur GPU, de très légers écarts restent
    # possibles d'un run à l'autre (certaines opérations n'y sont pas déterministes).
    tf.keras.utils.set_random_seed(prep["random_seed"])

    print("[INFO] Chargement données prétraitées…", flush=True)
    # X_test/y_test ne sont pas touchés ici : réservés au stage evaluate, pour un
    # jeu de test jamais vu ni par l'entraînement ni par l'early stopping.
    X_train = np.load(PROCESSED / "X_train.npy", mmap_mode="r")
    y_train = np.load(PROCESSED / "y_train.npy")
    print(f"[INFO] Train (avant split val) = {len(X_train)}", flush=True)

    ids = np.load(PROCESSED / "ids_train.npy")
    idx_train, idx_val = split_by_source(ids, tp["val_split"], prep["random_seed"])
    print(f"[INFO] Train={len(idx_train)}  Val={len(idx_val)}", flush=True)

    augment_params = p["augment"] | {"flip_horizontal": tp["flip_horizontal"]}

    class_weights = compute_class_weight(
        "balanced", classes=np.unique(y_train[idx_train]), y=y_train[idx_train]
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"[INFO] Class weights : {class_weight_dict}", flush=True)

    # class_weight appliqué via sample_weight dans MemmapSequence (pas via l'argument
    # class_weight de model.fit(), incompatible avec un Sequence custom sous Keras 3 —
    # voir ds_covid.data.MemmapSequence). Le split val ne doit pas être pondéré : la
    # pondération ne doit affecter que la loss d'entraînement, pas val_loss (monitorée
    # par EarlyStopping/ReduceLROnPlateau).
    train_seq = MemmapSequence(
        X_train, y_train, batch_size=tp["batch_size"], shuffle=True,
        # Chaque image passe plusieurs fois par epoch, transformée différemment à chaque fois
        indices=np.tile(idx_train, tp["views_per_epoch"]), class_weight=class_weight_dict,
        x_transform=to_classifier_input,
        augment=make_batch_augmenter(augment_params, with_masks=False),
    )
    val_seq = MemmapSequence(
        X_train, y_train, batch_size=tp["batch_size"], shuffle=False, indices=idx_val,
        x_transform=to_classifier_input,
    )

    store = CheckpointStore(
        CHECKPOINTS_DIR / "classification",
        compute_fingerprint(
            {"train": tp, "augment": p["augment"], "seed": prep["random_seed"]}, CHECKPOINT_INPUTS
        ),
    )

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", mlp["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(mlp["experiment_name"])

    flat_params = flatten_params(p)
    flat_params["train.epochs"] = tp["epochs"]
    flat_params["train.batch_size"] = tp["batch_size"]
    flat_params["train.learning_rate"] = tp["learning_rate"]
    flat_params["train.val_split"] = tp["val_split"]
    flat_params["preprocess.img_size"] = prep["img_size"]

    with DualMlflowRun(mlp["experiment_name"]) as tracking:
        tracking.log_params(flat_params)
        tracking.log_tags(collect_run_tags(PARAMS_FILE, p, mlp["model_name"]))
        tracking.log_config_artifact(PARAMS_FILE)

        model, base, phases = build_classifier(tp, (img_h, img_w, 1))

        def make_callbacks(epochs_before: int) -> list:
            """Callbacks neufs pour une phase ; la courbe MLflow continue celle d'avant."""
            return [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=tp["early_stopping_patience"], restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
                TqdmCallback(verbose=2),  # 1 barre epoch/epoch (temps écoulé/restant), pas de reset par batch
                # métriques loguées dans les deux MLflow
                MlflowEpochLogger(step_offset=epochs_before, mirror=tracking),
            ]

        epochs_run = fit_phases(model, base, phases, train_seq, val_seq, store, make_callbacks)

        # EarlyStopping a restauré les poids de la meilleure epoch : on mesure ce
        # modèle-là, pas la dernière epoch (même principe que train_segmentation.py).
        eval_metrics = model.evaluate(val_seq, verbose=0, return_dict=True)
        val_acc  = float(eval_metrics["accuracy"])
        val_loss = float(eval_metrics["loss"])

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "classification.keras"
        model.save(model_path)

        try:
            mlflow.keras.log_model(model, name="model",
                                   registered_model_name=mlp["model_name"])
        except Exception as error:
            print(f"[WARN] Enregistrement local MLflow ignoré : {error}", flush=True)

        tracking.log_model(model, "model")
        tracking.register_model(mlp["model_name"])

        metrics = {
            "val_accuracy": val_acc,
            "val_loss":     val_loss,
            "epochs":       epochs_run,  # peut être < tp["epochs"] (early stopping)
        }
        tracking.log_metrics(build_final_metrics(metrics))
        METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        store.clear()  # stage terminé : le prochain entraînement repart de zéro

        print(f"[INFO] val_accuracy={val_acc:.4f}  val_loss={val_loss:.4f}", flush=True)
        print(f"[INFO] Modèle → {model_path}", flush=True)


if __name__ == "__main__":
    main()
