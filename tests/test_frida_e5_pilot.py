import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines/rusentne"))

import frida_e5 as e5
import frida_e5_pilot as pilot
from frida_e2_search import metrics


def test_paired_delta_matches_direct_resampling():
    groups = np.array(["c", "a", "a", "b", "c", "d"])
    y = np.array([0, 1, -1, 0, 1, -1])
    a = np.array([1, 1, -1, 0, 0, 0])
    b = np.array([0, -1, -1, 0, 1, -1])
    unique = np.unique(groups)
    samples = np.random.default_rng(e5.SEED).choice(unique, size=(50, len(unique)))
    deltas = []
    for sample in samples:
        rows = np.concatenate([np.flatnonzero(groups == g) for g in sample])
        deltas.append(metrics(y[rows], b[rows])["f1_pn"] - metrics(y[rows], a[rows])["f1_pn"])
    got = pilot.paired_delta(y, a, b, groups, repeats=len(samples))
    assert got["ci95"] == pytest.approx(np.percentile(deltas, [2.5, 97.5]))
    assert got["delta_f1_pn"] == pytest.approx(metrics(y, b)["f1_pn"] - metrics(y, a)["f1_pn"])


def test_calibration_excludes_scored_groups(monkeypatch):
    inner = np.array([0, 1, 0, 2, 1, 2])
    y = np.array([-1, 0, 1, 1, 0, -1])
    probs = np.eye(3)[y + 1]
    seen = []

    def search(labels, p, grid):
        test = inner == len(seen)
        assert np.array_equal(labels, y[~test])
        assert np.array_equal(p, probs[~test])
        seen.append(test)
        return None, (200, 200)

    monkeypatch.setattr(pilot, "grid_search", search)
    pred, _ = pilot.crossfit(y, probs, inner)
    assert len(seen) == 3
    assert np.array_equal(pred, y)


def test_refit_pauses_and_restores_trained_adapter_and_head(tmp_path, monkeypatch):
    monkeypatch.setattr(e5, "RUNS", tmp_path)
    monkeypatch.setattr(e5, "load_encodings", lambda path: [path.name])
    args = SimpleNamespace(run_id="pilot", max_steps_this_call=1, resume=True)
    run = e5.run_dir(args.run_id)
    calls = []

    def fake_train(*args):
        status = e5.Status("pilot")
        status.set("refit-e5b-train", "paused", hash="abc", steps=1)
        calls.append("pause")

    def make_model():
        model = torch.nn.Module()
        model.head = torch.nn.Linear(2, 1)
        model.q_proj = torch.nn.Linear(2, 2)
        model.v_proj = torch.nn.Linear(2, 2)
        return model

    def fake_load():
        calls.append("load")
        return SimpleNamespace(model=make_model(), tokenizer=SimpleNamespace(pad_token_id=0))

    def fake_eval(model, encoded, pad_id):
        assert encoded == ["encoded-validation.npz"]
        assert not model.training
        assert (model.head.weight == 7).all()
        assert (model.q_proj.B.weight == 3).all()
        assert (model.v_proj.A.weight == 5).all()
        return "scored"

    monkeypatch.setattr(e5, "train_lora", fake_train)
    monkeypatch.setattr(e5, "load_model", fake_load)
    monkeypatch.setattr(e5, "eval_probs", fake_eval)
    params = (args, run, "e5b", 1, np.array([0]), "refit-e5b", "abc")
    assert e5.refit_lora(*params) is None
    assert e5.Status("pilot").get("refit-e5b")["status"] == "paused"
    assert calls == ["pause"]

    trained = make_model()
    e5.inject_lora(trained, "e5b")
    with torch.no_grad():
        trained.head.weight.fill_(7)
        trained.q_proj.B.weight.fill_(3)
        trained.v_proj.A.weight.fill_(5)
    optimizer = torch.optim.AdamW(trained.parameters())
    state = {"epoch": 1, "next_batch": 0, "steps_done": 2, "batch_order": None}
    e5.save_lora_checkpoint(
        run / "refit/e5b/train/last.pt", trained, trained.head, optimizer, None, state
    )
    e5.Status("pilot").set("refit-e5b-train", "done", hash="abc", steps=2)
    assert e5.refit_lora(*params) == "scored"
    assert calls == ["pause", "load"]


def test_oom_reduces_microbatch_for_one_update_only(tmp_path, monkeypatch):
    monkeypatch.setattr(e5, "RUNS", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Module()
    model.head = torch.nn.Linear(2, 1)
    decide = SimpleNamespace(model=model, tokenizer=SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(e5, "load_model", lambda: decide)
    sizes = []

    def step(model, head, scaler, sequences, labels, pad_id):
        sizes.append(len(labels))
        if len(sizes) == 1:
            raise torch.cuda.OutOfMemoryError()
        head.weight.sum().backward()
        return 0.1

    monkeypatch.setattr(e5, "lora_step", step)
    run = e5.run_dir("pilot")
    run.mkdir()
    (run / "folds.tsv").write_text("row_id\tfold\n")
    e5.train_lora(
        SimpleNamespace(run_id="pilot"), "e5b", [[[1], [2], [3]]] * 8,
        np.zeros(8), [], run / "e5b", "test", "abc", 1, None, False,
    )
    assert sizes == [4, 2, 2, 4]
    assert e5.Status("pilot").get("test")["steps"] == 2
