"""Сборка OOF-логитов Giga и честное сравнение правил выбора чекпойнта.

Вход — дампы giga/checkpoints/oof/fold<k>/eval_e{epoch}h{half}.tsv после
прогона giga/train_oof.py в Colab. Все OOF-строки unseen для своей фолдовой
модели, поэтому это единственная локальная площадка, сопоставимая с финальным
тестом (100% unseen). Правила: best — чекпойнт с максимумом F1-PN на своём
фолде (протокол коллеги), last — последние пол-эпохи (без отбора). Парный
бутстрэп по нормализованным предложениям, 10 000 повторов, seed 42.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
OOF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "giga/checkpoints/oof"
OUT = Path(__file__).resolve().parent / "e10_oof"
LABELS = [-1, 0, 1]


def f1_pn(y, p):
    return 100 * f1_score(y, p, average="macro", labels=[-1, 1], zero_division=0)


def f1_macro(y, p):
    return 100 * f1_score(y, p, average="macro", labels=LABELS, zero_division=0)


def md_table(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "|" + "|".join("---" for _ in frame.columns) + "|"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main():
    rows = pd.read_csv(ROOT / "data/rusentne/train_data.csv", sep="\t", keep_default_na=False)
    groups = rows.sentence.str.casefold().str.split().str.join(" ").to_numpy()
    gold = rows.label.to_numpy()

    dumps = {}
    for path in sorted(OOF.glob("fold*/eval_e*h*.tsv")):
        fold = int(path.parent.name.removeprefix("fold"))
        epoch, half = map(int, path.stem.removeprefix("eval_e").split("h"))
        frame = pd.read_csv(path, sep="\t")
        assert len(frame) == len(frame.fold_row_id.unique()), path
        dumps[(fold, epoch, half)] = frame

    folds = sorted({k[0] for k in dumps})
    assert folds == list(range(len(folds))), "Пропущены фолды: " + str(folds)

    preds = {"best": {}, "last": {}}
    table = []
    for fold in folds:
        keys = [k for k in dumps if k[0] == fold]
        scores = {k: f1_pn(gold[dumps[k].fold_row_id.to_numpy()],
                           dumps[k][["logit_neg", "logit_neu", "logit_pos"]].to_numpy().argmax(1) - 1)
                  for k in keys}
        best = max(scores, key=scores.get)
        last = max(keys, key=lambda k: (k[1], k[2]))
        for rule, key in (("best", best), ("last", last)):
            frame = dumps[key]
            preds[rule][fold] = pd.Series(frame[["logit_neg", "logit_neu", "logit_pos"]]
                                          .to_numpy().argmax(1) - 1, index=frame.fold_row_id.to_numpy())
        table.append(dict(fold=fold, rows=len(dumps[last].fold_row_id),
                          best_f1_pn=round(scores[best], 2), best_at=f"e{best[1]}h{best[2]}",
                          last_f1_pn=round(scores[last], 2),
                          spread=round(max(scores.values()) - min(scores.values()), 2)))

    # Сборка OOF: каждая строка train встречается ровно в одном фолде.
    assembled = {}
    for rule, per_fold in preds.items():
        series = pd.concat(per_fold.values())
        assert len(series) == len(gold) and series.index.is_unique
        assembled[rule] = series.sort_index().to_numpy()

    score_rows = []
    for rule, p in assembled.items():
        score_rows.append(dict(rule=rule, f1_pn=round(f1_pn(gold, p), 2),
                               macro_f1=round(f1_macro(gold, p), 2),
                               accuracy=round((p == gold).mean() * 100, 2),
                               **{f"f1_{c}": round(100 * f1_score(gold, p, average=None,
                                                                  labels=[c], zero_division=0)[0], 2)
                                  for c in LABELS}))
    scores = pd.DataFrame(score_rows)

    # Парный бутстрэп best против last по предложениям.
    _, ids = np.unique(groups, return_inverse=True)
    idx = np.random.default_rng(42).integers(len(ids), size=(10_000, len(ids)))
    diffs = []
    for sample in idx:
        a = assembled["best"][sample]
        b = assembled["last"][sample]
        diffs.append(f1_pn(gold[sample], a) - f1_pn(gold[sample], b))
    diffs = np.array(diffs)
    ci = np.percentile(diffs, [2.5, 97.5])

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(OUT / "folds.tsv", sep="\t", index=False)
    scores.to_csv(OUT / "scores.tsv", sep="\t", index=False)
    report = [
        "# Giga OOF — выбор чекпойнта без dev",
        "",
        f"Фолдов: {len(folds)}, OOF-строк: {len(gold)} (все unseen для своей модели).",
        "",
        "## Правила",
        "",
        md_table(scores),
        "",
        "## Фолды",
        "",
        md_table(pd.DataFrame(table)),
        "",
        "## Бутстрэп best − last",
        "",
        f"Δ F1-PN = {diffs.mean():+.2f}, 95% ДИ [{ci[0]:+.2f}; {ci[1]:+.2f}]",
        "",
        "Сверка с коллегой (dev, другой протокол): F1-PN 69.02, unseen 64.33.",
        "OOF обучен на 4/5 train и не выбирался по dev — число может отличаться.",
    ]
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print("\n".join(report))
    print("\nФайлы:", OUT)


if __name__ == "__main__":
    main()