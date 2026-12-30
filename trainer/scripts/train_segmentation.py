"""Stage DVC — Entraînement du U-Net de segmentation pulmonaire + tracking MLflow.

Lit  : data/processed/segmentation/{X,M}_train.npy (re-split en train/val en interne)
Écrit: data/models/segmentation.keras  +  outputs/segmentation_metrics.json

Avec --half 1 ou 2, entraîne un U-Net auxiliaire sur une moitié des images seulement et
écrit data/models/mask_unet_N.keras + outputs/mask_unet_N_metrics.json. Il ne sert qu'à
dessiner les masks d'entraînement de l'autre moitié (predict_masks.py) : ni API, ni Registry.

Entraînement en 2 phases (cf. build_unet) : l'encoder MobileNetV2 pré-entraîné ne doit
pas être fine-tuné en entier dès le départ avec un LR élevé, sous peine de détruire les
poids ImageNet (le val_dice s'effondre en 1-2 epochs si on dégèle tout dès le début).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import mlflow
import mlflow.keras
import numpy as np
import tensorflow as tf
import yaml
from dotenv import load_dotenv
from tqdm.keras import TqdmCallback

TRAINER_ROOT = Path(__file__).parent.parent
REPO_ROOT = TRAINER_ROOT.parent
sys.path.insert(0, str(TRAINER_ROOT / "src"))

load_dotenv(REPO_ROOT / ".env")

from ds_covid.augmentation import make_batch_augmenter  # noqa: E402
from ds_covid.checkpointing import (  # noqa: E402
    CheckpointStore,
    compute_fingerprint,
    fit_resumable,
)
from ds_covid.data import MemmapSequence  # noqa: E402
from ds_covid.devices import (  # noqa: E402
    create_strategy,
    drop_unshareable_samples,
)
from ds_covid.mlflow_utils import (  # noqa: E402
    DualMlflowRun,
    MlflowEpochLogger,
    build_final_metrics,
    collect_run_tags,
    flatten_params,
)
from ds_covid.normalization import to_mask_target, to_unet_input  # noqa: E402
from ds_covid.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PARAMS_FILE,
    SEGMENTATION_DIR,
)
from ds_covid.segmentation import (  # noqa: E402
    build_unet,
    combined_loss,
    dice_coef,
    iou_metric,
)
from ds_covid.splitting import split_by_source, split_halves  # noqa: E402

PROCESSED = SEGMENTATION_DIR
FREEZE, FINE_TUNE = "freeze", "fine_tune"

# Tout ce qui, modifié, rend un checkpoint inutilisable
SOURCE_DIR = TRAINER_ROOT / "src" / "ds_covid"
CHECKPOINT_INPUTS = [
    PROCESSED / "X_train.npy", PROCESSED / "M_train.npy", PROCESSED / "ids_train.npy",
    Path(__file__), SOURCE_DIR / "segmentation.py", SOURCE_DIR / "data.py",
    SOURCE_DIR / "normalization.py", SOURCE_DIR / "splitting.py", SOURCE_DIR / "devices.py",
    SOURCE_DIR / "augmentation.py",
]


def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_metrics(name: str, metrics: dict) -> None:
    """Écrit les métriques du U-Net dans outputs/."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / f"{name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def skip_training(name: str) -> None:
    """Écrit les sorties attendues par DVC, vides : ce U-Net ne servirait à rien."""
    print(f"[INFO] {name} inutile (preprocess.train_masks: dataset)", flush=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / f"{name}.keras").write_bytes(b"")
    write_metrics(name, {"skipped": True})


def main(half: int | None = None) -> None:
    """Entraîne le U-Net final, ou un U-Net auxiliaire si `half` vaut 1 ou 2."""
    p    = load_params()
    sp   = p["segmentation"]
    mlp  = p["mlflow"]
    prep = p["preprocess"]
    img_h, img_w = prep["img_size"]
    name = "segmentation" if half is None else f"mask_unet_{half}"
    if half is not None and prep["train_masks"] == "dataset":
        skip_training(name)
        return

    # Poids initiaux, dropout et ordre des images. Sur GPU, de très légers écarts restent
    # possibles d'un run à l'autre (certaines opérations n'y sont pas déterministes).
    tf.keras.utils.set_random_seed(prep["random_seed"])

    print("[INFO] Chargement données prétraitées…", flush=True)
    X_train = np.load(PROCESSED / "X_train.npy", mmap_mode="r")
    M_train = np.load(PROCESSED / "M_train.npy", mmap_mode="r")
    ids = np.load(PROCESSED / "ids_train.npy")
    rows = np.arange(len(ids))
    if half is not None:
        rows = np.flatnonzero(split_halves(ids, prep["random_seed"]) == half)
    print(f"[INFO] {name} : train (avant split val) = {len(rows)}", flush=True)

    idx_train, idx_val = (
        rows[side] for side in split_by_source(ids[rows], sp["val_split"], prep["random_seed"])
    )
    print(f"[INFO] Train={len(idx_train)}  Val={len(idx_val)}", flush=True)

    strategy = create_strategy()
    replicas = strategy.num_replicas_in_sync
    print(f"[INFO] GPU utilisés en parallèle : {replicas}", flush=True)

    augment = make_batch_augmenter(p["augment"], with_masks=True)

    def make_sequence(indices: np.ndarray, gpu_batch_size: int, train: bool) -> MemmapSequence:
        """Sert les paires image/mask de `indices` ; mélange et augmente celles du train.

        Chaque GPU reçoit `gpu_batch_size` images : même mémoire et mêmes statistiques de
        BatchNorm quel que soit le nombre de GPU.
        """
        batch_size = gpu_batch_size * replicas
        return MemmapSequence(
            X_train, M_train, batch_size=batch_size, shuffle=train,
            augment=augment if train else None,
            indices=drop_unshareable_samples(indices, batch_size, replicas),
            x_transform=to_unet_input, y_transform=to_mask_target,
        )

    train_seq = make_sequence(idx_train, sp["batch_size"], train=True)
    val_seq   = make_sequence(idx_val, sp["batch_size"], train=False)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", mlp["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlp["segmentation_experiment_name"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{name}.keras"
    store = CheckpointStore(
        CHECKPOINTS_DIR / name,
        compute_fingerprint(
            {"segmentation": sp, "augment": p["augment"], "seed": prep["random_seed"], "half": half},
            CHECKPOINT_INPUTS,
        ),
    )
    # Hors de data/models : DVC y supprime segmentation.keras avant de relancer le stage,
    # ce qui ferait perdre le meilleur modèle au moment d'une reprise.
    best_path = store.directory / "best.keras"

    with DualMlflowRun(mlp["segmentation_experiment_name"]) as tracking:
        tracking.log_params(flatten_params(p) | {"segmentation.gpus": replicas})
        tracking.log_tags(
            collect_run_tags(PARAMS_FILE, p, mlp["segmentation_model_name"])
            | {"segmentation.training_half": half or "all"}
        )
        tracking.log_config_artifact(PARAMS_FILE)

        with strategy.scope():
            model, encoder = build_unet((img_h, img_w, 1), encoder_weights=sp["encoder_weights"])

        # Une seule instance de ModelCheckpoint, réutilisée entre les 2 phases : Keras
        # conserve son état `.best` d'une instance à l'autre, donc la phase 2 sait ne pas
        # écraser best_path si son point de départ est moins bon que le meilleur de la
        # phase 1 (cf. TODO.md #9 — une nouvelle instance par phase réinitialise `.best`
        # à +inf et fait perdre cette comparaison).
        checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True)

        # --- Phase 1 : encoder gelé, seul le decoder (initialisé aléatoirement) apprend ---
        if store.in_phase(FINE_TUNE):
            freeze_epochs_run = store.meta["extra"]["freeze_epochs_run"]
        else:
            for layer in encoder.layers:
                layer.trainable = False

            with strategy.scope():
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(sp["freeze_lr"]),
                    loss=combined_loss, metrics=[dice_coef, iou_metric],
                )
            print(f"--- Phase 1/2 : decoder seul (encoder gelé), jusqu'à {sp['freeze_epochs']} epochs ---", flush=True)

            freeze_epochs_run = fit_resumable(
                model, train_seq, val_seq, sp["freeze_epochs"],
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                    # Le decoder seul (encoder gelé) peut quand même déstabiliser à LR constant
                    # une fois qu'il a bien convergé (chute brutale observée en pratique après
                    # ~6 epochs à ce LR) ; ce ReduceLROnPlateau baisse le LR avant que ça arrive.
                    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
                    checkpoint_cb,
                    TqdmCallback(desc="Phase 1/2 (decoder)", verbose=2),
                    MlflowEpochLogger(mirror=tracking),  # métriques loguées dans les deux MLflow
                ],
                store=store,
                phase=FREEZE,
            )

        # --- Phase 2 : encoder dégelé, fine-tuning complet avec un LR beaucoup plus bas ---
        for layer in encoder.layers:
            layer.trainable = True

        # LR très inférieur à celui de la phase 1 (cf. params.yaml segmentation.fine_tune_lr
        # vs freeze_lr) : l'objectif est d'affiner les features ImageNet à la marge, pas de
        # les réapprendre — un LR aussi haut qu'en phase 1 les détruirait (effondrement du
        # val_dice observé en pratique en fine-tunant tout d'un coup à un LR élevé).
        with strategy.scope():
            model.compile(
                optimizer=tf.keras.optimizers.Adam(sp["fine_tune_lr"]),
                loss=combined_loss, metrics=[dice_coef, iou_metric],
            )
        print(f"--- Phase 2/2 : fine-tuning complet, jusqu'à {sp['fine_tune_epochs']} epochs ---", flush=True)

        # Fine-tuner tout l'encoder demande de stocker les gradients/activations de tout le
        # réseau : ça peut faire déborder la mémoire GPU au même batch size qu'en phase 1.
        train_seq_ft = make_sequence(idx_train, sp["fine_tune_batch_size"], train=True)
        val_seq_ft   = make_sequence(idx_val, sp["fine_tune_batch_size"], train=False)

        fine_tune_epochs_run = fit_resumable(
            model, train_seq_ft, val_seq_ft, sp["fine_tune_epochs"],
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
                checkpoint_cb,
                TqdmCallback(desc="Phase 2/2 (fine-tune)", verbose=2),
                # step_offset = épochs réellement écoulées en phase 1 (peut être < freeze_epochs
                # si EarlyStopping a coupé court) : la timeline MLflow reste continue entre les 2 phases.
                MlflowEpochLogger(step_offset=freeze_epochs_run, mirror=tracking),
            ],
            store=store,
            phase=FINE_TUNE,
            extra={"freeze_epochs_run": freeze_epochs_run},
        )

        # ModelCheckpoint a déjà sauvegardé le meilleur modèle des 2 phases sur best_path ;
        # on recharge ces poids avant de mesurer/logger, au cas où la dernière epoch de la
        # phase 2 ne serait pas la meilleure (restore_best_weights ne couvre que la phase où
        # il est actif — cf. checkpoint_cb ci-dessus pour la comparaison inter-phases).
        model.load_weights(best_path)
        shutil.copyfile(best_path, model_path)

        # Recalcule les métriques sur le modèle effectivement rechargé plutôt que de logger
        # celles de la dernière epoch de la phase 2 (cf. TODO.md #10 — ces deux valeurs
        # peuvent diverger : dernière epoch ≠ meilleure epoch ≠ poids rechargés depuis
        # model_path). evaluate_segmentation.py applique déjà ce principe sur le test set.
        eval_metrics = model.evaluate(val_seq_ft, verbose=0, return_dict=True)
        val_dice = float(eval_metrics["dice_coef"])
        val_iou  = float(eval_metrics["iou_metric"])
        val_loss = float(eval_metrics["loss"])
        mlflow.log_metrics({"val_dice": val_dice, "val_iou": val_iou, "val_loss": val_loss})

        # Passerelle de promotion (TODO.md #12) : sous le seuil, le modèle reste un artefact
        # du run (traçable, rejouable) mais n'entre pas dans le Model Registry — évite de le
        # polluer avec un modèle sous-performant. Comparaison à un éventuel modèle déjà en
        # stage "Production" : volontairement hors scope (cf. CHANTIER_INFRA_SERVICES.md #4 —
        # mlflow reste write-only pour l'instant, sujet à trancher séparément).
        # Un U-Net auxiliaire n'est jamais envoyé à MLflow : seules ses métriques le sont.
        min_val_dice = sp["min_val_dice"]
        promoted = half is None and val_dice >= min_val_dice
        if half is not None:
            if val_dice < min_val_dice:
                print(f"[WARN] {name} : val_dice={val_dice:.4f} < {min_val_dice:.4f}, "
                      "les masks d'entraînement du classifieur seront médiocres.", flush=True)
        elif promoted:
            mlflow.keras.log_model(model, name="model", registered_model_name=mlp["segmentation_model_name"])
        else:
            mlflow.keras.log_model(model, name="model")
            print(
                f"[WARN] val_dice={val_dice:.4f} < min_val_dice={min_val_dice:.4f} — "
                "modèle NON enregistré dans le Model Registry (reste artefact du run).",
                flush=True,
            )
        if half is None:
            tracking.log_model(model, "model")
        if promoted:
            tracking.register_model(mlp["segmentation_model_name"])
        mlflow.log_metric("registered", int(promoted))

        metrics = {
            "val_dice":  val_dice,
            "val_iou":   val_iou,
            "val_loss":  val_loss,
            "registered": promoted,
            "freeze_epochs_run":    freeze_epochs_run,
            "fine_tune_epochs_run": fine_tune_epochs_run,
        }
        tracking.log_metrics(build_final_metrics(metrics))
        write_metrics(name, metrics)

        store.clear()  # stage terminé : le prochain entraînement repart de zéro

        print(f"[INFO] val_dice={val_dice:.4f}  val_iou={val_iou:.4f}  val_loss={val_loss:.4f}", flush=True)
        print(f"[INFO] Modèle → {model_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du U-Net")
    parser.add_argument("--half", type=int, choices=(1, 2), help="U-Net auxiliaire sur cette moitié des images")
    main(parser.parse_args().half)
