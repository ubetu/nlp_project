"""E10d DIAGNOSTIC: meta-model (LR/HGB/ExtraTrees) on base-model logits +
entity/text/retrieval features. Local CPU, no fitting on final test.

HONESTY: no OOF exists (Colab quota). Base checkpoints (Q ep2, U ep3) were
selected using dev itself, so CV numbers here are OPTIMISTIC — this answers
"is there learnable signal beyond equal weights?", not "is the ensemble
better?". Grouped 5-fold CV on dev sentences (same normalization as the OOF
plan), 5 seeds (42..46). CatBoost unavailable on this Mac; HistGradientBoosting
stands in. Fixed references (soft_GQU, G-only) come from predictions.tsv as-is.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

BASE = Path("baselines/rusentne")
OUT = BASE / "e10d"
SEEDS = (42, 43, 44, 45, 46)
COLS = ["negative", "neutral", "positive"]
# model key -> source; J has votes only (no logits), F/E/D are probs+weights
BASE_MODELS = ["G", "Q", "U", "R", "F", "E", "D"]
FILES = {
    "G": "giga/checkpoints/unsloth/validation.tsv",
    "R": "giga/checkpoints/unsloth_r64_b16/validation.tsv",
    "Q": "qwen_llm/checkpoints/dev.tsv",
    "U": "qwen_llm/checkpoints/unseen.tsv",
    "F": BASE / "frida_e9/e9d/validation.tsv",
    "E": BASE / "frida_e8/validation.tsv",
    "D": BASE / "frida_e9/e9e/validation.tsv",
}
NEG_RE = re.compile(r"не|нет|ни |отказ|запрет|борь|протест|критик", re.I)
CMP_RE = re.compile(r"чем|более|менее|лучше|хуже|выше|ниже|сравн|превосх", re.I)
QUOTE_RE = re.compile(r"[«»\"“”']")


def norm_sentence(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("ё", "е")).strip()


def group_key(frame):
    return frame["sentence"].map(norm_sentence)


def f1_pn(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=[-1, 1], average="macro") * 100


def base_logits(frame):
    """Per-model logits matrix (n_rows, 3) for BASE_MODELS + J votes."""
    out, j_votes = {}, None
    for key in BASE_MODELS:
        path = Path(FILES[key])
        df = pd.read_csv(path, sep="\t", keep_default_na=False)
        if not np.array_equal(df.row_id.to_numpy(), frame.index.to_numpy()):
            raise ValueError(f"row_id mismatch in {path}")
        if not df[["entity", "label"]].equals(frame[["entity", "label"]]):
            raise ValueError(f"entity/label mismatch in {path}")
        if key in "FED":
            weights = json.loads(path.with_name("selection.json").read_text())["weights"]
            p = df[COLS].to_numpy(float)
            if (p < 0).any() or not np.allclose(p.sum(1), 1):
                raise ValueError(path)
            z = np.log(np.maximum(p, 1e-30)) + np.log([weights[k] for k in COLS])
        else:
            z = df[["logit_neg", "logit_neu", "logit_pos"]].to_numpy(float)
            if not np.array_equal(z.argmax(1) - 1, df.prediction.to_numpy(int)):
                raise ValueError(f"score mismatch in {path}")
        out[key] = z
    pred = pd.read_csv(BASE / "e10/predictions.tsv", sep="\t")
    j_votes = pred["J"].to_numpy(int)
    return out, j_votes


def build_features(frame, train):
    logits, j_votes = base_logits(frame)
    feats, names = [], []

    def add(block, keys):
        feats.append(block)
        names.extend(keys)

    ent_counts = train["entity"].value_counts()
    ent_freq_s = frame["entity"].map(ent_counts).fillna(0)
    ent_freq = ent_freq_s.to_numpy(float)
    ent_stats = pd.DataFrame(index=frame.index)
    for lab, col in [(-1, "en"), (0, "e0"), (1, "e1")]:
        cnt = train.loc[train["label"] == lab, "entity"].value_counts()
        ent_stats[col] = frame["entity"].map(cnt).fillna(0.0)
    ent_stats = ent_stats.div(ent_freq_s.replace(0, np.nan), axis=0).fillna(0.0).to_numpy(float)

    group_sizes = group_key(frame).value_counts()
    sent_len = frame["sentence"].astype(str).str.len().to_numpy(float)
    n_ent = group_key(frame).map(group_sizes).to_numpy(float)

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    corpus = np.concatenate([train["sentence"].astype(str).to_numpy(), frame["sentence"].astype(str).to_numpy()])
    tfidf.fit(corpus)
    n_train = len(train)
    dev_t = tfidf.transform(frame["sentence"].astype(str).to_numpy())[:n_train * 0 + len(frame)]
    tr_t = tfidf.transform(train["sentence"].astype(str).to_numpy())
    sim = (dev_t @ tr_t.T).toarray()
    train_lab = train["label"].to_numpy(int)
    pos_sim = np.where(train_lab == 1, sim, -np.inf).max(1)
    neg_sim = np.where(train_lab == -1, sim, -np.inf).max(1)
    pos_sim = np.where(np.isfinite(pos_sim), pos_sim, 0.0)
    neg_sim = np.where(np.isfinite(neg_sim), neg_sim, 0.0)
    top5 = np.sort(sim, axis=1)[:, -5:].mean(1)

    def cues(pattern):
        return frame["sentence"].astype(str).map(lambda s: bool(pattern.search(s))).to_numpy(float)[:, None]

    for key in BASE_MODELS:
        z = logits[key]
        p = softmax(z, axis=1)
        s = np.sort(p, axis=1)
        add(np.column_stack([p, s[:, -1] - s[:, -2]]),
            [f"{key}_p{i}" for i in range(3)] + [f"{key}_margin"])
        ent = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
        add(ent[:, None], [f"{key}_ent"])
    add(np.eye(3, dtype=int)[j_votes + 1], ["J_vote0", "J_vote1", "J_vote2"])
    stack = np.stack([logits[k] for k in ("G", "Q", "U")])
    ps = softmax(stack, axis=2)
    add(np.column_stack([ps.mean(0), ps.std(0), np.eye(3)[stack.argmax(2)].sum(0)]),
        [f"gqu_p{i}" for i in range(3)] + [f"gqu_std{i}" for i in range(3)] + ["gqu_votes0", "gqu_votes1", "gqu_votes2"])
    add(np.column_stack([np.abs(stack - stack.mean(0)).mean((0, 2)), sim.max(1), pos_sim - neg_sim, top5,
                         sent_len, n_ent, ent_freq[:, None], ent_stats,
                         cues(QUOTE_RE), cues(NEG_RE), cues(CMP_RE)]),
        ["pair_l1", "sim_max", "sim_pos_minus_neg", "sim_top5", "sent_len", "n_ent", "ent_freq",
         "ent_p_neg", "ent_p_neu", "ent_p_pos", "cue_quote", "cue_neg", "cue_cmp"])
    for tag in ["COUNTRY", "NATIONALITY", "ORGANIZATION", "PERSON", "PROFESSION"]:
        add((frame["entity_tag"] == tag).to_numpy(float)[:, None], [f"tag_{tag}"])
    add(frame[["entity_pos_start_rel", "entity_pos_end_rel"]].to_numpy(float), ["pos_start", "pos_end"])
    add(frame["entity"].astype(str).str.len().to_numpy(float)[:, None], ["ent_len"])
    return np.column_stack(feats), names


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv("data/rusentne/validation_data_labeled.csv", sep="\t", keep_default_na=False)
    train = pd.read_csv("data/rusentne/train_data.csv", sep="\t", keep_default_na=False)
    pred = pd.read_csv(BASE / "e10/predictions.tsv", sep="\t")
    X, names = build_features(frame, train)
    y = frame["label"].to_numpy(int)
    groups = group_key(frame)
    unseen = frame["unseen"].to_numpy(bool) if "unseen" in frame else pred["unseen"].to_numpy(bool)
    fixed = {"soft_GQU": pred["soft_GQU"].to_numpy(int), "G_only": pred["G"].to_numpy(int)}

    rows = []
    for name, model in [
        ("LR", lambda: LogisticRegression(max_iter=3000, C=1.0)),
        ("HGB", lambda: HistGradientBoostingClassifier(max_iter=300, random_state=0)),
        ("ET", lambda: ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=0)),
    ]:
        scores = {"all": [], "unseen": []}
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            oof = np.zeros(len(y), int)
            for tr_idx, te_idx in cv.split(X, y, groups):
                scaler = StandardScaler().fit(X[tr_idx])
                m = model()
                if name == "LR":
                    m.fit(scaler.transform(X[tr_idx]), y[tr_idx])
                    oof[te_idx] = m.predict(scaler.transform(X[te_idx]))
                else:
                    m.fit(X[tr_idx], y[tr_idx])
                    oof[te_idx] = m.predict(X[te_idx])
            scores["all"].append(f1_pn(y, oof))
            scores["unseen"].append(f1_pn(y[unseen], oof[unseen]))
        rows.append({"model": name, "f1_pn": np.mean(scores["all"]), "ci": np.std(scores["all"]),
                     "f1_pn_unseen": np.mean(scores["unseen"]), "unseen_ci": np.std(scores["unseen"])})
    for name, vals in fixed.items():
        rows.append({"model": f"fixed_{name}", "f1_pn": f1_pn(y, vals), "ci": 0.0,
                     "f1_pn_unseen": f1_pn(y[unseen], vals[unseen]), "unseen_ci": 0.0})
    res = pd.DataFrame(rows).sort_values("f1_pn", ascending=False)
    res.to_json(OUT / "summary.json", orient="records", indent=2)
    (OUT / "features.json").write_text(json.dumps(names, indent=1))
    print(res.round(3).to_string(index=False))
    print(f"\nfeatures: {len(names)}, rows: {len(y)}, unseen: {int(unseen.sum())}")


if __name__ == "__main__":
    main()