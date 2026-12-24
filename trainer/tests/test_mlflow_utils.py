"""Tests unitaires du double tracking MLflow local et DagsHub."""
import os
from unittest.mock import Mock

import pytest
from ds_covid import mlflow_utils
from ds_covid.mlflow_utils import DualMlflowRun
from mlflow.exceptions import MlflowException


def test_configure_remote_restores_mlflow_environment(monkeypatch):
    """L'initialisation DagsHub ne doit pas modifier l'environnement local."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://local-mlflow:5000")
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "http://local-mlflow:5000")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "local-user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "local-password")
    monkeypatch.setenv("DAGSHUB_MLFLOW_TRACKING_URI", "https://dagshub.example/mlflow")
    monkeypatch.setenv("DAGSHUB_USERNAME", "dagshub-user")
    monkeypatch.setenv("DAGSHUB_TOKEN", "dagshub-token")

    remote_client = Mock()
    remote_client.get_experiment_by_name.return_value = Mock(experiment_id="1")
    monkeypatch.setattr("ds_covid.mlflow_utils.MlflowClient", lambda **_: remote_client)

    DualMlflowRun("experiment")._configure_remote()

    assert os.environ["MLFLOW_TRACKING_URI"] == "http://local-mlflow:5000"
    assert os.environ["MLFLOW_REGISTRY_URI"] == "http://local-mlflow:5000"
    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "local-user"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "local-password"


def test_log_remote_metrics_uses_dagshub_credentials_only_during_call(monkeypatch):
    """Chaque métrique distante reçoit les credentials DagsHub et le bon step."""
    mirror = DualMlflowRun("experiment")
    mirror.remote_client = Mock()
    mirror.remote_run_id = "remote-run"
    mirror._remote_environment = {
        "MLFLOW_TRACKING_USERNAME": "dagshub-user",
        "MLFLOW_TRACKING_PASSWORD": "dagshub-token",
    }
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    credentials_seen = []

    def log_metric(*args, **kwargs):
        credentials_seen.append(
            (
                os.environ["MLFLOW_TRACKING_USERNAME"],
                os.environ["MLFLOW_TRACKING_PASSWORD"],
                args,
                kwargs,
            )
        )

    mirror.remote_client.log_metric.side_effect = log_metric

    mirror.log_remote_metrics({"val_loss": 0.25}, step=4)

    assert credentials_seen == [
        (
            "dagshub-user",
            "dagshub-token",
            ("remote-run", "val_loss", 0.25),
            {"step": 4},
        )
    ]
    assert "MLFLOW_TRACKING_USERNAME" not in os.environ
    assert "MLFLOW_TRACKING_PASSWORD" not in os.environ


def test_configure_remote_retries_run_creation_after_new_experiment(monkeypatch):
    """DagsHub peut exiger un court délai avant le premier run d'une expérience."""
    monkeypatch.setenv("DAGSHUB_MLFLOW_TRACKING_URI", "https://dagshub.example/mlflow")
    monkeypatch.setenv("DAGSHUB_USERNAME", "dagshub-user")
    monkeypatch.setenv("DAGSHUB_TOKEN", "dagshub-token")
    monkeypatch.setattr("ds_covid.mlflow_utils.time.sleep", lambda _: None)

    remote_client = Mock()
    remote_client.get_experiment_by_name.return_value = None
    remote_client.create_experiment.return_value = "42"
    remote_client.create_run.side_effect = [
        RuntimeError("experiment not ready"),
        Mock(info=Mock(run_id="remote-run")),
    ]
    monkeypatch.setattr("ds_covid.mlflow_utils.MlflowClient", lambda **_: remote_client)

    mirror = DualMlflowRun("classification")
    mirror._configure_remote()

    assert mirror.remote_run_id == "remote-run"
    assert remote_client.create_run.call_count == 2
    assert remote_client.create_run.call_args.kwargs == {
        "experiment_id": "42",
        "tags": {},
    }


@pytest.fixture
def mirror(monkeypatch):
    """Miroir connecté à un faux client, sans attente réelle."""
    monkeypatch.setattr("ds_covid.mlflow_utils.time.sleep", lambda _: None)
    monkeypatch.setattr(mlflow_utils, "_REMOTE_RETRY_COOLDOWN_SECONDS", 0)
    run = DualMlflowRun("experiment")
    run.remote_client = Mock()
    run.remote_run_id = "remote-run"
    return run


def test_metrics_written_during_an_outage_are_sent_afterwards(mirror):
    log_metric = mirror.remote_client.log_metric
    log_metric.side_effect = ConnectionError("down")
    mirror.log_remote_metrics({"val_loss": 0.5}, step=0)
    mirror.log_remote_metrics({"val_loss": 0.4}, step=1)
    log_metric.reset_mock(side_effect=True)

    mirror.log_remote_metrics({"val_loss": 0.3}, step=2)

    assert [c.kwargs["step"] for c in log_metric.call_args_list] == [0, 1, 2]
    assert not mirror._pending


def test_no_remote_attempt_during_cooldown(mirror, monkeypatch):
    monkeypatch.setattr(mlflow_utils, "_REMOTE_RETRY_COOLDOWN_SECONDS", 3600)
    mirror.remote_client.log_metric.side_effect = ConnectionError("down")
    mirror.log_remote_metrics({"a": 1.0, "b": 2.0, "c": 3.0})
    assert mirror.remote_client.log_metric.call_count == 1
    assert len(mirror._pending) == 3


def test_refused_write_does_not_block_the_next_ones(mirror):
    refused = MlflowException.invalid_parameter_value("bad")
    mirror.remote_client.log_metric.side_effect = [refused, None]
    mirror.log_remote_metrics({"a": 1.0, "b": 2.0})
    assert mirror.remote_client.log_metric.call_count == 2
    assert not mirror._pending


@pytest.mark.parametrize(
    "error", [ConnectionError("down"), MlflowException.invalid_parameter_value("refused")]
)
def test_model_is_not_registered_when_its_upload_failed(mirror, monkeypatch, error):
    monkeypatch.setattr("ds_covid.mlflow_utils.mlflow.keras.save_model", lambda *_: None)
    mirror.remote_client.log_artifacts.side_effect = error
    mirror.log_model(Mock(), "model")
    mirror.register_model("classification")
    mirror.remote_client.create_model_version.assert_not_called()
    assert not mirror._pending


def test_model_is_registered_after_upload(mirror, monkeypatch):
    monkeypatch.setattr("ds_covid.mlflow_utils.mlflow.keras.save_model", lambda *_: None)
    mirror.log_model(Mock(), "model")
    mirror.register_model("classification")
    mirror.remote_client.create_model_version.assert_called_once()
