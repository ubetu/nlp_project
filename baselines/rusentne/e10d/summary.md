# E10d (diagnostic): meta-model on logits+features vs fixed equal weights

## Protocol
- Features (68): per-model softmax probs/entropy/margin for G,Q,U,R,F,E,D (F/E/D logits
  reconstructed as log(p)+log(w) from selection.json, same as e10.py); J votes one-hot;
  GQU cross-model mean/std/votes/pair-L1; entity tag one-hot, mention len, rel position,
  train entity freq + label distribution; sentence len, group size, quote/negation/comparative
  regex cues; TF-IDF char_wb(3,5) nearest-train sims (max, pos-neg diff, top5 mean).
- Target: label {-1,0,1}. Models: LogisticRegression(C=1, standardized), HistGradientBoosting(300),
  ExtraTrees(300). CatBoost unavailable locally (HGB stand-in).
- CV: StratifiedGroupKFold(5) by normalized sentence, seeds 42..46. References from
  predictions.tsv as-is (soft_GQU, G-only).

## Results (F1-PN, mean over 5 seeds; ci = std)
| model | dev | dev-unseen |
|---|---|---|
| **fixed soft_GQU** | **72.10** | **68.77** |
| LR | 70.10 ± 0.55 | 66.16 ± 0.57 |
| ET | 69.95 ± 0.27 | 66.12 ± 0.34 |
| fixed G-only | 69.02 | 64.33 |
| HGB | 68.71 ± 0.50 | 65.22 ± 0.58 |

## Verdict
No meta-model beats fixed equal-weight soft_GQU — on dev and on dev-unseen — under
OPTIMISTIC conditions (Q/U checkpoints were selected using dev itself). Consistent with
e10_check learned-blend results (71.19..71.69 < 72.10). Learnable-signal direction (E10c/E10d
stacking) is closed on dev; honest re-test requires OOF (blocked: Colab quota = 0).

## Caveats
- Optimistic bias: base checkpoint selection used dev; meta-CV inherits it.
- G-only 69.02 here vs 71.46 in paste-1 table: paste-1 cites a different record; local
  metrics.json/validation.tsv/predictions.tsv are internally consistent (69.02/64.33).
  Flagged, not chased (references used are the LB-consistent ones).
- Seen/unseen flag NOT used as a feature (constant 0 on final test).