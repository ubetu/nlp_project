"""Evaluate saved E8 predictions against E5a on validation."""

import numpy as np

from frida_e2_search import CLASSES, metrics
from frida_e5 import sentence_groups
from frida_e5_pilot import paired_delta


def _validate(frame, pred, name):
    if not np.array_equal(frame.index, pred.row_id) or not frame[
        ["entity", "label"]
    ].equals(pred[["entity", "label"]]):
        raise ValueError(f"{name}: mismatched rows")
    p = pred[CLASSES].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError(f"{name}: invalid probabilities")
    if not np.array_equal(pred.prediction_before, p.argmax(1) - 1):
        raise ValueError(f"{name}: invalid raw labels")
    if not pred.prediction.isin([-1, 0, 1]).all():
        raise ValueError(f"{name}: invalid weighted labels")
    return pred.prediction.to_numpy()


def evaluate(validation, train, baseline, result):
    ref = _validate(validation, baseline, "baseline")
    after = _validate(validation, result, "result")
    y = validation.label.to_numpy()
    groups = sentence_groups(validation)

    def subset(mask):
        return {
            "rows": int(mask.sum()),
            "after": metrics(y[mask], after[mask]),
            "baseline": metrics(y[mask], ref[mask]),
        }

    return {
        "rows": len(y),
        "before": metrics(y, result.prediction_before.to_numpy()),
        "after": metrics(y, after),
        "baseline": metrics(y, ref),
        "paired": {
            **paired_delta(y, ref, after, groups),
            "units": len(np.unique(groups)),
            "seed": 42,
            "repeats": 10_000,
        },
        "unseen": subset(~validation.sentence.isin(train.sentence).to_numpy()),
        "by_entity_tag": {
            tag: subset(validation.entity_tag.to_numpy() == tag)
            for tag in sorted(validation.entity_tag.unique())
        },
    }
