"""CPU-only tests for the E5 pipeline; model-dependent checks run in Colab smoke."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines/rusentne"))

import frida_e5
from frida_e2_search import metrics
from frida_zeroshot import LABELS, QUESTION_E1B, request


def fake_row(sentence="кот спал", entity="кот", start=0, end=3, index=7):
    return SimpleNamespace(
        sentence=sentence,
        entity=entity,
        entity_pos_start_rel=start,
        entity_pos_end_rel=end,
        label=0,
        Index=index,
    )


def test_request_marks_span_and_rejects_bad_span():
    row = fake_row()
    item = request(row, QUESTION_E1B)
    assert item["state"].startswith("<target>кот</target> спал")
    with pytest.raises(ValueError):
        request(fake_row(entity="пёс"), QUESTION_E1B)


def test_candidate_order_is_negative_neutral_positive():
    assert [LABELS[name] for name in ("negative", "neutral", "positive")] == [-1, 0, 1]


def test_length_sort_batches_partition_rows():
    lengths = np.array([5, 300, 12, 7, 250, 9, 301, 4])
    encoded = [[[1] * n for _ in range(len(LABELS))] for n in lengths]
    order = frida_e5.sorted_order(encoded)
    assert order.tolist() == sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches = [order[i : i + 3] for i in range(0, len(order), 3)]
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(lengths)))


def test_last_token_index_survives_padding():
    lengths = torch.tensor([3, 5, 2])
    hidden = torch.arange(3 * 5 * 2, dtype=torch.float32).reshape(3, 5, 2)
    rows = torch.arange(3)
    features = hidden[rows, lengths - 1]
    assert features.tolist() == [[4.0, 5.0], [18.0, 19.0], [22.0, 23.0]]


def test_metrics_matches_known_values():
    y = np.array([-1, 0, 1, -1, 1])
    pred = np.array([-1, 0, 1, 1, -1])
    report = metrics(y, pred)
    assert report["f1_macro"] == pytest.approx((0.5 + 1.0 + 0.5) / 3, rel=1e-9)
    assert report["confusion_matrix"] == [[1, 0, 1], [0, 1, 0], [1, 0, 1]]


def test_folds_keep_groups_together_and_cover_rows():
    rng = np.random.default_rng(0)
    sentences = [f"предложение {i // 2}" for i in range(40)]
    train = pd.DataFrame(
        {"sentence": sentences, "label": rng.integers(-1, 2, len(sentences))}
    )
    assignment = frida_e5._split_folds(train, 3, 42)
    assert set(assignment.tolist()) <= {0, 1, 2}
    groups = frida_e5.sentence_groups(train)
    for group in set(groups):
        assert len({assignment[i] for i in np.nonzero(groups == group)[0]}) == 1


def test_build_folds_rejects_wrong_dataset_size():
    train = pd.DataFrame(
        {
            "sentence": [f"фраза {i}" for i in range(20)],
            "label": [-1, 0, 1] * 6 + [-1, 0],
        }
    )
    with pytest.raises(ValueError, match="groups"):
        frida_e5.build_folds(train, 3, 42)


def test_pick_best_prefers_smaller_epoch_then_smaller_lr():
    scores = {(2, 1e-3): 0.5, (1, 1e-3): 0.5, (1, 1e-4): 0.4, (0, 1e-4): 0.3}
    assert frida_e5.pick_best(scores) == (1, 1e-3)
    assert frida_e5.pick_best({1: 0.5, 2: 0.5, 3: 0.4}) == 1


def test_lora_batch_rule():
    assert frida_e5.lora_batch_rule("e5b", [[1] * 300, [1] * 20]) == 4
    assert frida_e5.lora_batch_rule("e5c", [[1] * 300, [1] * 20]) == 2
    assert frida_e5.lora_batch_rule("e5c", [[1] * 216, [1] * 20]) == 4


def test_epoch_order_is_deterministic_permutation():
    lengths = np.arange(1, 51)
    encoded = [[[1] * n for _ in range(len(LABELS))] for n in lengths]
    first = frida_e5.epoch_order(encoded, 1, 43)
    second = frida_e5.epoch_order(encoded, 1, 43)
    assert np.array_equal(first, second)
    assert sorted(first.tolist()) == list(range(50))
    assert not np.array_equal(first, frida_e5.epoch_order(encoded, 2, 44))


def test_lora_zero_b_reproduces_base_and_gradients_flow():
    base = torch.nn.Linear(8, 4)
    lora = frida_e5.LoraLinear(base)
    x = torch.randn(5, 8)
    assert torch.allclose(lora(x), base(x), atol=1e-7)
    with torch.no_grad():
        lora.B.weight.normal_()
    assert not torch.allclose(lora(x), base(x), atol=1e-6)
    x.requires_grad_(True)
    lora(x).sum().backward()
    assert lora.A.weight.grad is not None and torch.isfinite(lora.A.weight.grad).all()
    assert lora.B.weight.grad is not None and torch.isfinite(lora.B.weight.grad).all()
    assert base.weight.requires_grad is False


def test_load_features_rejects_corrupt_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(frida_e5, "CACHE", tmp_path)
    monkeypatch.setitem(frida_e5.EXPECTED_ROWS, "train", 10)
    monkeypatch.setattr(frida_e5, "HEAD_UNITS", 2)
    (tmp_path / "manifest-train.json").write_text("{}")
    np.save(tmp_path / "features-train.npy", np.zeros((5, 3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Corrupt"):
        frida_e5.load_features("train")
    array = np.zeros((10, 3, 2), dtype=np.float32)
    array[0, 0, 0] = np.nan
    np.save(tmp_path / "features-train.npy", array)
    with pytest.raises(ValueError, match="non-finite"):
        frida_e5.load_features("train")


def test_oof_rejects_missing_fold(tmp_path, monkeypatch):
    monkeypatch.setattr(frida_e5, "CACHE", tmp_path)
    run = tmp_path / "run"
    (run / "e5b" / "fold0").mkdir(parents=True)
    np.save(run / "e5b" / "fold0" / "epoch1.npy", np.zeros((10, 3), dtype=np.float32))
    folds = pd.DataFrame({"row_id": np.arange(20), "fold": [0] * 10 + [1] * 10})
    folds.to_csv(run / "folds.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="missing"):
        frida_e5.oof_probs(run, "e5b", 1)