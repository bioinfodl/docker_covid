"""InceptionV3 replaces the CNN only under a fixed rule, and is fine-tuned safely."""
import sys
from pathlib import Path

import pytest
from ds_covid.models import build_inception, set_base_trainable
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import compare_pretrained as script  # noqa: E402

SIZE = 75  # the smallest image InceptionV3 accepts


def _scores(f1: float, recall: float) -> dict:
    values = {"macro_f1": f1, "covid_recall": recall, "covid_precision": 0.9, "accuracy": 0.9}
    return dict.fromkeys(("val", "test"), values)


@pytest.mark.parametrize(("f1_scores", "recall", "adopted"), [
    ((0.92, 0.93), 0.90, True),
    ((0.95, 0.90), 0.90, False),    # one seed does no better
    ((0.905, 0.906), 0.90, False),  # gain too small for a network this big
    ((0.92, 0.93), 0.89, False),    # more COVID missed
])
def test_the_rule_asks_for_a_clear_gain_without_missing_more_covid(f1_scores, recall, adopted):
    result = script.summarize({
        seed: {"cnn": _scores(0.90, 0.90), "inception_v3": _scores(f1, recall)}
        for seed, f1 in enumerate(f1_scores)
    })
    assert result["adopt_inception"] is adopted


def test_batch_normalization_stays_frozen():
    model, base = build_inception((SIZE, SIZE, 1), weights=None)
    set_base_trainable(base, False)
    assert len(model.trainable_variables) == 2  # output layer only
    set_base_trainable(base, True)
    assert len(model.trainable_variables) > 90
    assert not any(la.trainable for la in model.layers if isinstance(la, layers.BatchNormalization))
