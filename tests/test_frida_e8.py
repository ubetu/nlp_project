import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines/rusentne"))

import frida_e8 as e8
import frida_e8_eval as ev


@pytest.mark.parametrize("kind", e8.HEADS)
def test_head(kind):
    x = torch.randn(8, 3, 5)
    mean, scale = e8.normalize(x[:6])
    z = (x - mean) / scale
    base = torch.nn.Linear(5, 1)
    head = e8.Head(kind, 5, base)
    logits = head(x, z)
    assert logits.shape == (8, 3)
    if kind == "residual":
        torch.testing.assert_close(logits, base(x).squeeze(-1))
        assert not base.weight.requires_grad
    if kind == "two_stage":
        torch.testing.assert_close(logits.exp().sum(1), torch.ones(8))
    torch.nn.functional.cross_entropy(logits, torch.arange(8) % 3).backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)


def test_crossfit_excludes_holdout(monkeypatch):
    y = np.arange(18)
    outer, inner = y // 6, y % 3
    fits = []

    def spy(labels, p, steps):
        fits.append(labels.tolist())
        return [1, 1, 1]

    monkeypatch.setattr(e8, "calibrate", spy)
    monkeypatch.setattr(e8, "metrics", lambda y, pred: None)
    e8.crossfit(y, np.ones((18, 3)) / 3, outer, inner)
    assert fits == [y[(outer == k) & (inner != j)].tolist() for k in range(3) for j in range(3)]


def test_eval_weighted_labels_and_slices(monkeypatch):
    val = pd.DataFrame({
        "sentence": ["a", "a", "b"], "entity": ["x", "y", "x"],
        "entity_tag": ["P", "P", "N"], "label": [-1, 1, 0],
    })
    pred = val[["entity", "label"]].copy()
    pred["row_id"] = val.index
    pred[e8.CLASSES] = [[0.4, 0.5, 0.1], [0.1, 0.5, 0.4], [0.1, 0.8, 0.1]]
    pred["prediction_before"] = 0
    pred["prediction"] = val.label
    baseline = pred.assign(prediction=0)
    monkeypatch.setattr(ev, "paired_delta", lambda *args: {})
    r = ev.evaluate(val, val.iloc[:1], baseline, pred)
    assert r["before"]["f1_pn"] == r["baseline"]["f1_pn"] == 0
    assert r["after"]["f1_pn"] == 1
    assert r["unseen"]["rows"] == 1
    assert r["by_entity_tag"]["P"]["rows"] == 2
    with pytest.raises(ValueError):
        ev.evaluate(val, val, baseline, pred.iloc[::-1])
    with pytest.raises(ValueError):
        ev.evaluate(val, val, baseline, pred.assign(positive=np.nan))
