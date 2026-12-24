"""Callback Keras pour logger les métriques dans MLflow au fil de l'entraînement.

mlflow.keras.autolog() a été évalué et écarté : sur un entraînement en plusieurs
phases avec des model.fit() successifs dans le même run (cf. train_segmentation.py,
phase freeze puis fine-tune), il tente de relogger le paramètre "epochs" avec une
valeur différente à la 2e phase, ce que MLflow interdit (MlflowException avalée en
warning) — la 2e phase se retrouve alors silencieusement non trackée. Ce callback,
plus simple, ne logue que les métriques (jamais les paramètres) donc n'a pas ce
problème, et permet un décalage de step explicite pour enchaîner plusieurs phases
sur une timeline continue.
"""

import os
import platform
import tempfile
import time
from collections import deque
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Iterator

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import tensorflow as tf


_REMOTE_RUN_CREATION_ATTEMPTS = 3
_REMOTE_RUN_CREATION_RETRY_DELAY_SECONDS = 1
_REMOTE_RETRY_COOLDOWN_SECONDS = 60
_REMOTE_FINAL_ATTEMPTS = 3
_RETRYABLE_CLIENT_ERRORS = (408, 429)


def _is_permanent(error: Exception) -> bool:
    """Tell a refused request (4xx) from an outage worth retrying."""
    if not isinstance(error, MlflowException):
        return False
    status = error.get_http_status_code()
    return 400 <= status < 500 and status not in _RETRYABLE_CLIENT_ERRORS


class DualMlflowRun:
    """Keep the local MLflow run and optionally mirror it to DagsHub.

    Remote writes go through an ordered queue: an outage delays them instead of
    dropping them or disabling the mirror, and never stops the training.
    """

    def __init__(self, experiment_name: str, run_name: str | None = None):
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.remote_client = None
        self.remote_run_id = None
        self._remote_environment: dict[str, str] = {}
        self._pending: deque = deque()
        self._retry_at = 0.0
        self._remote_model_logged = False

    def __enter__(self):
        self.local_run = mlflow.start_run(run_name=self.run_name)
        self._configure_remote()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        status = "FAILED" if exc_type else "FINISHED"
        if exc_type is SystemExit:  # arrêt volontaire, repris au prochain lancement
            status = "KILLED"
        if self.remote_client and self.remote_run_id:
            self._remote_call(
                self.remote_client.set_terminated,
                self.remote_run_id,
                status=status,
            )
            if not self._flush_with_retries():
                print(
                    f"[WARN] DagsHub injoignable : {len(self._pending)} écriture(s) non "
                    "envoyée(s). Le run MLflow local est complet.",
                    flush=True,
                )
        mlflow.end_run(status=status)
        return False

    @contextmanager
    def _remote_credentials(self) -> Iterator[None]:
        """Expose temporairement les credentials requis par le client DagsHub."""
        previous_environment = {
            key: os.environ.get(key) for key in self._remote_environment
        }
        try:
            os.environ.update(self._remote_environment)
            yield
        finally:
            for key, value in previous_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _configure_remote(self):
        tracking_uri = os.getenv("DAGSHUB_MLFLOW_TRACKING_URI")
        username = os.getenv("DAGSHUB_USERNAME")
        token = os.getenv("DAGSHUB_TOKEN")
        if not token or token.startswith("${"):
            token = os.getenv("REMOTE_S3_ACCESS_KEY")
        if not all((tracking_uri, username, token)):
            return

        self._remote_environment = {
            "MLFLOW_TRACKING_URI": tracking_uri,
            "MLFLOW_REGISTRY_URI": tracking_uri,
            "MLFLOW_TRACKING_USERNAME": username,
            "MLFLOW_TRACKING_PASSWORD": token,
        }
        operation = "initialisation du client"
        try:
            with self._remote_credentials():
                self.remote_client = MlflowClient(
                    tracking_uri=tracking_uri,
                    registry_uri=tracking_uri,
                )
                operation = "lecture de l'expérience"
                experiment = self.remote_client.get_experiment_by_name(
                    self.experiment_name
                )
                operation = "création de l'expérience"
                experiment_id = (
                    self.remote_client.create_experiment(self.experiment_name)
                    if experiment is None
                    else experiment.experiment_id
                )
                operation = "création du run"
                self.remote_run_id = self._create_remote_run(experiment_id)
        except Exception as error:  # Remote tracking must not stop local training.
            print(
                f"[WARN] DagsHub MLflow indisponible pendant {operation} "
                f"({type(error).__name__}: {getattr(error, 'error_code', 'unknown')})",
                flush=True,
            )
            self.remote_client = None
            self.remote_run_id = None

    def _create_remote_run(self, experiment_id: str) -> str:
        """Crée le run DagsHub en tolérant sa cohérence éventuelle après création d'expérience."""
        tags = {"mlflow.runName": self.run_name} if self.run_name else {}
        for attempt in range(_REMOTE_RUN_CREATION_ATTEMPTS):
            try:
                return self.remote_client.create_run(
                    experiment_id=experiment_id,
                    tags=tags,
                ).info.run_id
            except Exception as error:  # noqa: BLE001 - le miroir distant est optionnel
                if attempt == _REMOTE_RUN_CREATION_ATTEMPTS - 1:
                    raise
                print(
                    "[WARN] Création du run DagsHub différée "
                    f"({type(error).__name__}), nouvel essai...",
                    flush=True,
                )
                time.sleep(_REMOTE_RUN_CREATION_RETRY_DELAY_SECONDS)

    def log_params(self, params: dict):
        mlflow.log_params(params)
        if self.remote_client and self.remote_run_id:
            for key, value in params.items():
                self._remote_call(
                    self.remote_client.log_param, self.remote_run_id, key, str(value)
                )

    def log_tags(self, tags: dict):
        """Enregistre les tags de reproductibilité dans les deux trackers."""
        normalized_tags = {key: str(value) for key, value in tags.items()}
        mlflow.set_tags(normalized_tags)
        if not self.remote_client or not self.remote_run_id:
            return
        for key, value in normalized_tags.items():
            self._remote_call(
                self.remote_client.set_tag, self.remote_run_id, key, value
            )

    def log_config_artifact(self, config_path: Path):
        """Enregistre le fichier de configuration dans les deux trackers."""
        if not config_path.is_file():
            return
        mlflow.log_artifact(str(config_path), artifact_path="config")
        if not self.remote_client or not self.remote_run_id:
            return
        self._remote_call(
            self.remote_client.log_artifact,
            self.remote_run_id,
            str(config_path),
            "config",
        )

    def log_metrics(self, metrics: dict, step: int = 0):
        mlflow.log_metrics(metrics, step=step)
        self.log_remote_metrics(metrics, step)

    def log_remote_metrics(self, metrics: dict, step: int = 0):
        if self.remote_client and self.remote_run_id:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self._remote_call(
                        self.remote_client.log_metric,
                        self.remote_run_id,
                        key,
                        float(value),
                        step=step,
                    )

    def log_model(self, model, artifact_path: str):
        """Envoie le modèle vers DagsHub (le run local le reçoit par ailleurs)."""
        if not self.remote_client or not self.remote_run_id:
            return
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "model"
            mlflow.keras.save_model(model, str(model_dir))

            def upload():
                """Seul un envoi réellement abouti autorise l'enregistrement du modèle."""
                self.remote_client.log_artifacts(
                    self.remote_run_id, str(model_dir), artifact_path
                )
                self._remote_model_logged = True

            self._remote_call(upload)
            # Le dossier temporaire disparaît ensuite : l'envoi doit aboutir ici.
            self._flush_with_retries()
            if not self._remote_model_logged:
                self._pending = deque(w for w in self._pending if w[0] is not upload)
                print("[WARN] Modèle non envoyé à DagsHub.", flush=True)

    def register_model(self, model_name: str, artifact_path: str = "model"):
        """Crée une version DagsHub du modèle miroir lorsqu'il est disponible."""
        if not self._remote_model_logged:
            return None
        try:
            with self._remote_credentials():
                try:
                    self.remote_client.get_registered_model(model_name)
                except Exception:  # noqa: BLE001
                    self.remote_client.create_registered_model(model_name)
                return self.remote_client.create_model_version(
                    name=model_name,
                    source=f"runs:/{self.remote_run_id}/{artifact_path}",
                    run_id=self.remote_run_id,
                )
        except Exception as error:  # noqa: BLE001
            print(f"[WARN] Enregistrement du modèle DagsHub ignoré : {error}", flush=True)
            return None

    def _remote_call(self, operation, *args, **kwargs):
        """Queue a remote write and send everything pending, unless in cooldown."""
        self._pending.append((operation, args, kwargs))
        if time.monotonic() >= self._retry_at:
            self._flush()

    def _flush(self) -> bool:
        """Send pending writes in order; stop at the first outage. True if all sent."""
        while self._pending:
            operation, args, kwargs = self._pending[0]
            try:
                with self._remote_credentials():
                    operation(*args, **kwargs)
            except Exception as error:  # noqa: BLE001 - le miroir distant est optionnel
                if not _is_permanent(error):
                    self._retry_at = time.monotonic() + _REMOTE_RETRY_COOLDOWN_SECONDS
                    print(
                        f"[WARN] DagsHub injoignable ({type(error).__name__}), "
                        f"{len(self._pending)} écriture(s) en attente",
                        flush=True,
                    )
                    return False
                print(f"[WARN] Écriture refusée par DagsHub, ignorée : {error}", flush=True)
            self._pending.popleft()
        return True

    def _flush_with_retries(self) -> bool:
        """Insist on sending everything: used when no later write will retry."""
        for attempt in range(_REMOTE_FINAL_ATTEMPTS):
            if self._flush():
                return True
            if attempt < _REMOTE_FINAL_ATTEMPTS - 1:
                time.sleep(_REMOTE_RUN_CREATION_RETRY_DELAY_SECONDS * 5 * (attempt + 1))
        return False


def flatten_params(params: dict, parent_key: str = "") -> dict:
    """Aplatit les paramètres YAML pour leur stockage dans MLflow."""
    flattened = {}
    for key, value in params.items():
        parameter_name = f"{parent_key}.{key}" if parent_key else key
        if isinstance(value, dict):
            flattened.update(flatten_params(value, parameter_name))
        else:
            flattened[parameter_name] = value
    return flattened


def build_final_metrics(metrics: dict) -> dict:
    """Préfixe les métriques finales pour préserver les courbes par epoch."""
    return {
        f"final_{key}": int(value) if isinstance(value, bool) else value
        for key, value in metrics.items()
        if isinstance(value, (bool, int, float))
    }


def collect_run_tags(config_path: Path, params: dict, model_name: str) -> dict:
    """Construit les tags de reproductibilité communs aux entraînements."""
    return {
        "config.file": config_path.name,
        "config.sha256": sha256(config_path.read_bytes()).hexdigest(),
        "config.img_size": params["preprocess"]["img_size"],
        "config.random_seed": params["preprocess"]["random_seed"],
        "mlflow.model_name": model_name,
        "runtime.python_version": platform.python_version(),
        "runtime.tensorflow_version": tf.__version__,
        "runtime.gpu_count": len(tf.config.list_physical_devices("GPU")),
    }


class MlflowEpochLogger(tf.keras.callbacks.Callback):
    """Logue les métriques de chaque epoch dans MLflow (loss, val_loss, etc.),
    au lieu d'un seul résumé après la fin de l'entraînement — permet de suivre
    la progression en temps réel dans l'UI MLflow pendant que le run tourne.
    """

    def __init__(self, step_offset: int = 0, mirror: DualMlflowRun | None = None):
        super().__init__()
        self.step_offset = step_offset
        self.mirror = mirror

    def on_epoch_end(self, epoch, logs=None):
        """Logue les métriques Keras de l'epoch courante au step step_offset + epoch."""
        if logs:
            step = self.step_offset + epoch
            mlflow.log_metrics(logs, step=step)
            if self.mirror:
                self.mirror.log_remote_metrics(logs, step=step)
