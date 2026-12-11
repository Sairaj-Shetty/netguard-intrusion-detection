# NetGuard evaluation report

**Scope:** analysis of the recorded evaluation artifacts in this repository.
**Evidence sources:** `reports/metrics.json` (XGBoost and LightGBM holdout evaluation),
`reports/phase3_comparison.json` (three-model comparison, CNN training history),
`reports/phase3_comparison.csv`, `reports/phase1_summary.json` (dataset and split counts), and
`reports/figures/{xgboost,lightgbm}_confusion_matrix.png`.

**Everything numeric below is either**

- **[measured]** — copied from the JSON artifacts produced by the Phase 2/3 training runs, or
- **[derived]** — arithmetic on those recorded numbers (the derivation is stated wherever it matters), or
- **[hypothesis]** — a proposed explanation that the recorded evidence cannot confirm.

No metric in this report was produced by re-training, re-scoring, or simulating a model. No per-row
predictions or probability matrices were saved by the training scripts, so the analysis is limited to
aggregate counts.

---

## 1. Evaluation protocol as recorded

- Dataset: CIC-IDS2017 flow features after the Phase 1 pipeline — 2,522,362 rows × 79 columns
  (78 flow features + `Label`) **[measured]**, 308,381 duplicate rows removed from 2,830,743 input rows.
- Split: single stratified 80/20 holdout with `random_state=42`; 2,017,889 training rows and
  504,473 holdout rows **[measured]**.
- The holdout was excluded from model selection (RandomizedSearchCV on the training partition only)
  and from CNN early stopping (validation slice carved from the training partition).
- All three models were scored on the same holdout definition. The comparison JSON records the split
  policy, and Phase 3 re-derives the split with the same seed, stratification, and source file. Exact
  row identity is guaranteed only when the same Parquet is read with the same row order; row IDs or a
  dataset hash are **not** recorded.
- Targets are the five canonical classes; `Other` is a residual bucket (see §4.2).

## 2. Headline comparison

| Model | Macro-F1 | Macro PR-AUC | BENIGN FPR | Latency ms/row (10k rows) |
|---|---:|---:|---:|---:|
| XGBoost | 0.9333668 | 0.9680366 | 0.001190 | 0.001805 |
| LightGBM | 0.9287417 | 0.9663239 | 0.001336 | 0.012755 |
| CNN | 0.7028281 | 0.8607992 | 0.060167 | 0.026852 |

All values **[measured]** from `reports/phase3_comparison.csv` / `.json`.

Reading of the recorded numbers:

- XGBoost leads LightGBM by 0.0046251 macro-F1 and 0.0017127 macro PR-AUC **[derived]** — a small but
  consistent ordering across three independent summary statistics (macro-F1, macro PR-AUC, and BENIGN
  false positives: 499 versus 560 false positives out of 419,297 BENIGN rows) **[derived]**.
- The CNN is not competitive on this feature representation: 0.23 macro-F1 below XGBoost, and a BENIGN
  false-positive rate roughly 50× higher (0.060167 versus 0.001190 → 25,228 versus 499 BENIGN rows
  misclassified) **[derived]**.
- Latency is **not** a like-for-like algorithmic comparison. The Phase 2/3 report records that XGBoost
  ran with `device="cuda"` and LightGBM on CPU, while the CNN benchmark ran on the GPU as well
  (`"device": "cuda"` in the comparison JSON). The measured 7× gap between XGBoost and LightGBM mixes
  device and implementation effects and should not be read as "XGBoost's algorithm is 7× faster".
  **[measured device fields + hypothesis about attribution]**

## 3. Per-class results

### XGBoost

| Class | Precision | Recall | F1 | Holdout support |
|---|---:|---:|---:|---:|
| BENIGN | 1.0000 | 0.9988 | 0.9994 | 419,297 |
| DoS | 0.9982 | 0.9997 | 0.9990 | 64,355 |
| BruteForce | 0.9668 | 0.9581 | 0.9624 | 2,125 |
| PortScan | 0.9896 | 0.9993 | 0.9944 | 18,164 |
| Other | 0.6055 | 0.8628 | 0.7116 | 532 |

### LightGBM

| Class | Precision | Recall | F1 | Holdout support |
|---|---:|---:|---:|---:|
| BENIGN | 1.0000 | 0.9987 | 0.9993 | 419,297 |
| DoS | 0.9981 | 0.9998 | 0.9990 | 64,355 |
| BruteForce | 0.9736 | 0.9369 | 0.9549 | 2,125 |
| PortScan | 0.9897 | 0.9993 | 0.9945 | 18,164 |
| Other | 0.5594 | 0.9211 | 0.6960 | 532 |

### CNN

| Class | Precision | Recall | F1 | Holdout support |
|---|---:|---:|---:|---:|
| BENIGN | 0.9996 | 0.9398 | 0.9688 | 419,297 |
| DoS | 0.9264 | 0.9964 | 0.9601 | 64,355 |
| BruteForce | 0.5265 | 0.8833 | 0.6598 | 2,125 |
| PortScan | 0.7385 | 0.9971 | 0.8485 | 18,164 |
| Other | 0.0401 | 0.9737 | 0.0770 | 532 |

All **[measured]**. Macro-F1 is the unweighted mean of the five per-class F1 values, which is why the two
tree models score ~0.93 despite near-perfect majority-class behaviour: the rare classes pull the average
down.

## 4. Confusion matrices and the error budget

### 4.1 Matrices (rows = actual, columns = predicted) **[measured]**

**XGBoost**

| Actual \ Predicted | BENIGN | DoS | BruteForce | PortScan | Other |
|---|---:|---:|---:|---:|---:|
| **BENIGN** | 418,798 | 104 | 5 | 182 | 208 |
| **DoS** | 6 | 64,338 | 0 | 9 | 2 |
| **BruteForce** | 1 | 0 | 2,036 | 0 | 88 |
| **PortScan** | 2 | 8 | 2 | 18,151 | 1 |
| **Other** | 9 | 1 | 63 | 0 | 459 |

**LightGBM**

| Actual \ Predicted | BENIGN | DoS | BruteForce | PortScan | Other |
|---|---:|---:|---:|---:|---:|
| **BENIGN** | 418,737 | 113 | 20 | 181 | 246 |
| **DoS** | 4 | 64,342 | 0 | 7 | 2 |
| **BruteForce** | 0 | 0 | 1,991 | 0 | 134 |
| **PortScan** | 2 | 7 | 0 | 18,151 | 4 |
| **Other** | 7 | 1 | 34 | 0 | 490 |

**CNN**

| Actual \ Predicted | BENIGN | DoS | BruteForce | PortScan | Other |
|---|---:|---:|---:|---:|---:|
| **BENIGN** | 394,069 | 5,074 | 1,586 | 6,412 | 12,156 |
| **DoS** | 136 | 64,123 | 84 | 0 | 12 |
| **BruteForce** | 4 | 5 | 1,877 | 1 | 238 |
| **PortScan** | 19 | 17 | 13 | 18,111 | 4 |
| **Other** | 8 | 1 | 5 | 0 | 518 |

### 4.2 Error budget per class **[derived from the matrices]**

| Model | Class | Errors | Error rate | Largest off-diagonal target (count) |
|---|---|---:|---:|---|
| XGBoost | BENIGN | 499 | 0.12% | Other (208) |
| XGBoost | DoS | 17 | 0.03% | PortScan (9) |
| XGBoost | BruteForce | 89 | 4.19% | Other (88) |
| XGBoost | PortScan | 13 | 0.07% | DoS (8) |
| XGBoost | Other | 73 | 13.72% | BruteForce (63) |
| LightGBM | BENIGN | 560 | 0.13% | Other (246) |
| LightGBM | DoS | 13 | 0.02% | PortScan (7) |
| LightGBM | BruteForce | 134 | 6.31% | Other (134) |
| LightGBM | PortScan | 13 | 0.07% | DoS (7) |
| LightGBM | Other | 42 | 7.89% | BruteForce (34) |
| CNN | BENIGN | 25,228 | 6.02% | Other (12,156) |
| CNN | DoS | 232 | 0.36% | BENIGN (136) |
| CNN | BruteForce | 248 | 11.67% | Other (238) |
| CNN | PortScan | 53 | 0.29% | BENIGN (19) |
| CNN | Other | 14 | 2.63% | BENIGN (8) |

### 4.3 Predicted totals versus actual totals **[derived]**

| Model | BENIGN | DoS | BruteForce | PortScan | Other |
|---|---:|---:|---:|---:|---:|
| Actual support | 419,297 | 64,355 | 2,125 | 18,164 | 532 |
| XGBoost predicted | 418,816 | 64,451 | 2,106 | 18,342 | 758 |
| LightGBM predicted | 418,750 | 64,463 | 2,045 | 18,339 | 876 |
| CNN predicted | 394,236 | 69,220 | 3,565 | 24,524 | 12,928 |

The tree models over-predict `Other` by 1.4×–1.6× (758 and 876 predictions for 532 actual rows). The CNN
over-predicts it by 24× (12,928 for 532), and correspondingly under-predicts BENIGN by 25,061 rows.

## 5. Attack-class misclassifications

### 5.1 BruteForce — the second weakest class for every model

- XGBoost: 89 errors (4.19% of 2,125), of which 88 go to `Other` **[derived]**; recall 0.9581.
- LightGBM: 134 errors (6.31%), **all** of them BruteForce→Other **[measured matrix]**; recall 0.9369.
- CNN: 248 errors (11.67%), of which 238 go to `Other` **[derived]**; recall 0.8833.

The single dominant confusion direction for this class is BruteForce→Other in all three models. That
directionality is a measured property of the confusion matrices, not an interpretation.

**Hypothesis (not proven by the recorded evidence).** BruteForce flows in CIC-IDS2017 are generated by
repeated, short authentication attempts (FTP-Patator, SSH-Patator). `Other` contains the residual attack
families (for example Infiltration and the Web Attack variants such as Brute Force/XSS/SQL Injection).
Both groups are characterised by many short TCP sessions with comparable packet-size and inter-arrival
statistics, so a decision boundary learned from flow-level aggregates can plausibly place a minority of
BruteForce flows inside the `Other` region. This is consistent with the observed direction (BruteForce is
the more frequent label and leaks *into* the sparser bucket), but the artifacts do not contain the
per-flow feature values needed to confirm it.

### 5.2 `Other` — the residual bucket dominates the error profile

`Other` is 0.1055% of the dataset (2,662 of 2,522,362 rows) and 532 holdout rows **[measured]**, and it
merges several unrelated CIC-IDS2017 attack families into one label. Consequences recorded in the data:

| Model | Other precision | Other recall | False positives into `Other` | Composition of those false positives |
|---|---:|---:|---:|---|
| XGBoost | 0.6055 | 0.8628 | 299 (208 BENIGN + 88 BruteForce + 2 DoS + 1 PortScan) | 70% BENIGN |
| LightGBM | 0.5594 | 0.9211 | 386 (246 BENIGN + 134 BruteForce + 2 DoS + 4 PortScan) | 64% BENIGN |
| CNN | 0.0401 | 0.9737 | 12,410 (12,156 BENIGN + 238 BruteForce + 12 DoS + 4 PortScan) | 98% BENIGN |

Counts **[derived]**; precision/recall **[measured]**.

- The tree models trade a modest recall loss for a much higher precision than the CNN. XGBoost catches
  459/532 `Other` rows while emitting 758 `Other` predictions; the CNN catches 518/532 while emitting
  12,928.
- For the tree models, the cost of `Other` errors is quantitatively small in absolute terms (hundreds of
  rows) but dominates macro-F1 through the unweighted per-class mean: dropping `Other` from the average
  would raise XGBoost macro-F1 from 0.9334 to 0.9888 **[derived]**.

**Hypothesis.** The CNN's near-total recall with 4% precision is consistent with an over-wide `Other`
decision region induced by the balanced class-weighted loss (`Other` weight 189.42 versus BENIGN 0.24063,
a ratio of 787.19, computed from the recorded training counts with the standard balanced formula
**[derived]**). Under that loss, misclassifying a BENIGN flow as `Other` costs ~0.24 of the penalty of
missing an `Other` flow, so a broad region is a low-loss solution. The recorded validation-loss spikes
(epochs 7, 12 and 14 at 3.3293, 1.0757 and 3.7988 versus ~0.12–0.15 elsewhere **[measured]**) support the
weaker-optimisation part of this hypothesis but do not isolate its cause.

### 5.3 PortScan

- XGBoost and LightGBM: 13 errors each (0.07%), with recall ≈0.9993 and precision ≈0.990 — the best
  detected class after BENIGN/DoS **[derived]**.
- CNN: 53 errors (0.29% of PortScan) but 6,412 BENIGN rows predicted as PortScan, giving precision 0.7385
  **[measured]**. This is the single largest CNN false-positive source after `Other`, and it is a
  *precision* failure rather than a detection failure.
- The tree models' PortScan false positives are 181 (LightGBM) and 182 (XGBoost) BENIGN rows — roughly
  35× fewer than the CNN's.

### 5.4 DoS and BENIGN

- DoS is effectively solved by all three models: 17 errors (XGBoost), 13 (LightGBM), 232 (CNN)
  **[measured]**. The DoS support (64,355) is large enough that these rates are stable.
- BENIGN is where the models differ operationally: XGBoost 499 false positives (FPR 0.001190), LightGBM
  560 (0.001336), CNN 25,228 (0.060167) **[measured]**. In an intrusion-detection deployment, BENIGN false
  positives are the alert-fatigue cost, so this gap matters more than the macro-F1 gap suggests.

## 6. Uncertainty that the artifacts allow us to state

Precision/recall on small classes are sample statistics. Wilson 95% intervals **[derived]**:

| Quantity | Value | 95% interval |
|---|---:|---|
| XGBoost `Other` precision (459/758) | 0.6055 | 0.5703–0.6397 |
| XGBoost `Other` recall (459/532) | 0.8628 | 0.8309–0.8894 |
| LightGBM `Other` precision (490/876) | 0.5594 | 0.5263–0.5919 |
| LightGBM `Other` recall (490/532) | 0.9211 | 0.8950–0.9411 |
| CNN `Other` precision (518/12,928) | 0.0401 | 0.0368–0.0436 |
| CNN `Other` recall (518/532) | 0.9737 | 0.9563–0.9843 |
| XGBoost BruteForce recall (2,036/2,125) | 0.9581 | 0.9487–0.9658 |
| LightGBM BruteForce recall (1,991/2,125) | 0.9369 | 0.9258–0.9465 |

Practical reading: the XGBoost/LightGBM ordering on `Other` **precision** is within overlapping intervals,
so "XGBoost has better `Other` precision than LightGBM" is not a safe claim from this holdout alone; the
ordering on macro-F1 and BENIGN false positives is more robust because those quantities rest on much
larger denominators. The CNN's precision collapse, by contrast, is far outside any sampling noise.

## 7. What this report cannot establish

1. **No feature-level attribution.** The pipeline saved only aggregate metrics; per-row predictions,
   probability matrices, and SHAP/feature-attribution outputs were never persisted. Claims such as
   "`Total Fwd Packets` drives the BruteForce→Other confusion" would be unsupported.
2. **No causal statement about class weighting.** The CNN's behaviour is consistent with the recorded
   787.19 weight ratio, but the pipeline did not run an ablation without class weights, so the weight
   ratio is not isolated as *the* cause.
3. **No test-set-independent generalisation claim.** CIC-IDS2017 is a single capture environment; the
   recorded metrics describe this dataset, not deployment traffic.
4. **No device-fair latency comparison.** XGBoost was measured on GPU and LightGBM on CPU.
5. **No row-identity proof across models.** The three models share the same split configuration and
   seed; the comparison JSON does not record row hashes, so identical holdout membership is inferred
   from the pipeline rather than proven by artifact.

## 8. Reproducing this analysis

The report is derived only from tracked JSON. To re-derive every table:

```bash
cd netguard
python - <<'PY'
import json
c = json.load(open("reports/phase3_comparison.json"))["comparison"]
classes = ["BENIGN", "DoS", "BruteForce", "PortScan", "Other"]
for name, row in c.items():
    cm = row["holdout_metrics"]["confusion_matrix"]
    print(name, "macro_f1", row["macro_f1"])
    for i, cls in enumerate(classes):
        support, correct = sum(cm[i]), cm[i][i]
        predicted = sum(cm[r][i] for r in range(len(classes)))
        print(f"  {cls:11s} precision={correct/predicted:.4f} recall={correct/support:.4f} errors={support-correct}")
PY
```

To re-measure from scratch, the underlying commands are in `PHASE2.md` and `PHASE3.md`; they require the
CIC-IDS2017 data and retraining, which Phase 5 deliberately did not do.

## 9. Figures

- `reports/figures/xgboost_confusion_matrix.png`
- `reports/figures/lightgbm_confusion_matrix.png`
- `reports/figures/class_distribution.png` (log-scale class distribution from Phase 1)

No CNN confusion-matrix figure was produced by the original pipeline; the CNN matrix above is transcribed
from `reports/phase3_comparison.json`.
