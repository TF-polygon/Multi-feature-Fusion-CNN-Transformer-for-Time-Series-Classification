# MFCT-Net

**A Clustering-Based Feature Projection and Multi-Feature Fusion Deep Learning Framework for Financial Time-Series Classification.**

Geon-Hee Lee · Department of Artificial Intelligence, The Graduate School, Sejong University · M.S. Thesis (2026.02)

---

## Overview

The foreign exchange (FX) market is a massive, 24-hour, decentralized OTC market whose price series are non-stationary, noisy, and full of multi-scale dependencies. Deep-learning approaches to FX pattern classification typically run into two recurring obstacles:

1. **Labeling subjectivity.** Heuristic schemes like Triple Barrier Labeling (TBL) demand human-set thresholds and are sensitive to micro-noise, so the resulting labels are unstable.
2. **Information incompleteness.** A 1-D price stream alone does not expose the non-linear, phase-space, or recurrence structure that drives many financial regimes.

This project implements the framework proposed in the thesis to address both. It generates **objective pseudo-labels from DTW K-means clustering** on smoothed price windows, then projects each window into **three complementary 2-D representations (GASF, GADF, RP)** and fuses them inside a hybrid CNN-Transformer encoder — **MFCT-Net**.

![Proposed framework of MFCT-Net](images/framework_mfctnet.png)

---

## What MFCT-Net does

The full pipeline runs in four stages.

**Stage 1 — Data cleaning and windowing.** Raw 1-hour OHLCV bars are loaded, linearly interpolated, min-max normalized, then smoothed with LOWESS and sliced into windows of length `W`.

**Stage 2 — DTW K-means pseudo-labeling (CPL).** Each window is clustered with `tslearn.TimeSeriesKMeans` under DTW. The optimal `(W, K)` is decided from a grid sweep over `W ∈ {24, 48, 72, 96}` and `K ∈ [2, 15]`, using Elbow (WCSS), Silhouette, Calinski-Harabasz, and Davies-Bouldin together. The composite-normalized scores point to `K = 2` for every currency pair, with the optimal window size differing per symbol.

**Stage 3 — Feature projection.** Each labeled window is converted into three 2-D images via `pyts.image`: **GASF** (cosine-sum, captures absolute scale and trend correlation), **GADF** (sine-difference, captures phase change and direction), and **RP** (recurrence plot, captures non-linear phase-space recurrence). Images are stored either as per-class PNG folders or serialized into compact NPZ archives.

**Stage 4 — Multi-feature fusion learning.** A dedicated Conv block extracts local spatial features from each of the three projections. The three resulting maps are concatenated channel-wise, flattened to a token sequence, summed with a learnable positional embedding, and passed through a Transformer encoder. Global average pooling and a linear head produce the cluster-class prediction.

![Transformer layer input preparation](images/transformer_layer4.png)

Training uses AdamW with weight decay, cross-entropy loss, and Random Erasing as the data augmentation. The serialization step converts PNG folders into NPZ to keep IO and GPU memory in check on multi-channel batches.

---

## Experimental results

The framework was evaluated on four major FX pairs: **EUR/USD, GBP/USD, USD/CAD, USD/JPY**, all on 1-hour bars with roughly 33k samples each. Splits were 70 / 15 / 15 for train / validation / test. The optimal per-pair clustering conditions came out as `(W = 48, K = 2)` for EUR/USD and USD/JPY, `(W = 72, K = 2)` for GBP/USD, and `(W = 96, K = 2)` for USD/CAD.

### MFCT-Net with multi-feature fusion (K = 2)

| Symbol  | Accuracy | Precision | Recall | F1 |
|---------|----------|-----------|--------|----|
| EUR/USD | 98.57    | 98.57     | 98.59  | 98.58 |
| GBP/USD | 98.55    | 98.55     | 98.54  | 98.54 |
| USD/CAD | 98.83    | 98.82     | 98.82  | 98.82 |
| USD/JPY | 98.27    | 98.27     | 98.28  | 98.27 |

Performance stays in the 95.6 – 97.4 range when `K` rises to 3 or 4, but `K = 2` is the cleanest operating point both statistically (from the clustering metrics) and empirically.

![Final performance per currency pair](images/MFCT-Net_final_performance.png)

### Compared against CPL- and TBL-labeled baselines

Every model was trained twice, once on CPL labels and once on TBL labels, so the labeling scheme is isolated as an independent factor.

| Model     | Pair    | CPL PR | CPL RC | TBL PR | TBL RC |
|-----------|---------|--------|--------|--------|--------|
| **MFCT-Net (ours)** | EUR/USD | **98.57** | **98.59** | — | — |
| MFCT-Net  | GBP/USD | **98.55** | **98.54** | — | — |
| MFCT-Net  | USD/CAD | **98.82** | **98.82** | — | — |
| MFCT-Net  | USD/JPY | **98.27** | **98.28** | — | — |
| XGBoost   | EUR/USD | 96.01  | 96.12  | 60.45  | 60.28 |
| LGBM      | GBP/USD | 98.18  | 98.18  | 60.84  | 60.81 |
| CatBoost  | USD/JPY | 94.39  | 94.39  | 62.01  | 61.68 |
| CNN       | EUR/USD | 95.75  | 95.69  | 56.37  | 54.20 |
| LSTM      | USD/CAD | 95.60  | 95.33  | 54.03  | 53.04 |

(Full table — every model × every symbol — is in §IV.3 of the thesis.) The pattern is consistent: TBL labels cap every model in the high-50s to low-60s. Swapping in CPL lifts the same architectures by 30 – 40 percentage points, and MFCT-Net then squeezes out another 1 – 3 points on top.

![Performance comparison across configurations](images/MFCT-Net_performance_comparison.png)

### Single-feature ablation

Stripping the fusion module isolates how much each of the three projections contributes on its own.

| Feature | EUR/USD | GBP/USD | USD/CAD | USD/JPY |
|---------|---------|---------|---------|---------|
| GASF only | 51.08 | 55.26 | 67.08 | 63.86 |
| **GADF only** | **97.88** | **98.03** | **98.12** | **98.23** |
| RP only   | 52.45 | 54.66 | 56.98 | 65.51 |
| MFCT-Net (fusion) | 98.57 | 98.55 | 98.83 | 98.27 |

GADF carries most of the signal — the sine-difference encoding captures direction and momentum, which are the two minimum-required pieces of information for FX direction classification. GASF and RP on their own collapse, but they contribute structural and phase-space cues that the fusion model uses to push the last 0.3 – 0.7 percentage points and, more importantly, to stabilize learning across symbols.

---

## Discussion

The thesis frames the high numbers carefully, since 98%+ accuracy on a financial classification task always invites scrutiny. Three checks are reported.

**No overfitting signature.** Training and validation loss curves track each other across all four symbols, and validation does not diverge after 20 epochs. Random Erasing plus weight-decayed AdamW kept the gap closed without explicit dropout tuning.

**No label leakage by construction.** The 70 / 15 / 15 split is over data points, not over time, so test rows are never seen during training. DTW K-means does pick up global structure that could partially be inferred from training points, but no test sample directly enters the optimization. This caveat is acknowledged in the thesis — the model could be learning the structural features that imply the CPL label, which is precisely the intended behavior.

**Strong feature separability.** Confusion matrices show TP + TN dominating across every symbol, with FP and FN both small and roughly symmetric. The interpretation is that CPL transforms the noisy raw series into a representation with clean decision boundaries, and MFCT-Net's job is to use that cleanliness rather than to invent it. The fusion architecture is not over-engineered for the task; it is what makes the model robust across symbols where single-feature variants degrade unevenly.

The synthesis the thesis lands on: in non-stationary financial time series, **labeling strategy matters more than architecture**. Swapping TBL for CPL produces the bulk of the improvement, and the fusion architecture then converts that cleaner supervision signal into consistent 98%+ Precision and Recall.

---

## Conclusion and outlook

The thesis closes on three contributions and three open problems.

**Contributions.** First, CPL replaces threshold-based heuristic labels with cluster-derived objective labels, removing the user-set knobs that destabilize TBL-style schemes. Second, fusing GASF, GADF, and RP gives the encoder complementary information — magnitude, direction, recurrence — that no single projection covers alone. Third, the CNN-Transformer hybrid uses CNN for local spatial structure and Transformer for long-range dependency, and the combination outperforms 1-D LSTM/GRU/CNN baselines and 2-D single-feature variants across every symbol.

**Practical implication.** The 98%+ Precision means that when MFCT-Net emits a positive signal, the chance of a real positive outcome is correspondingly high — directly lowering the risk of capital loss from false-positive trades. The framework is positioned as a module inside automated trading and FX-hedging systems, not as a standalone predictor.

**Open problems.** Robustness needs validation under crisis-period and out-of-distribution market data. Latency needs ablation-driven model compression before real-time inference is plausible. Trust needs Attention/CAM-based explanations so that the predictions are auditable. And the framework currently consumes preprocessed inputs, so an end-to-end variant that does smoothing and projection inside the network would make production integration much simpler.

---

## Repository layout

```
.
├── pyproject.toml
├── images/                  # Paper figures used in this README
├── notebooks/
│   └── figures.ipynb        # Paper-figure reproduction notebook
├── scripts/                 # Thin CLI entry points (argparse only)
└── src/mfctnet/
    ├── config.py
    ├── data/                # CSV loading, smoothing, datasets, NPZ serialization
    ├── labeling/            # Triple Barrier Labeling + cluster-label helpers
    ├── clustering/          # DTW K-means + (W, K) grid + selection
    ├── features/            # GASF / GADF / RP projection
    ├── models/
    │   ├── mfct_net.py      # MFCT-Net + double/single-feature ablations
    │   ├── boosting/        # XGBoost / LightGBM / CatBoost baselines
    │   └── compared/        # CNN, CNN-LSTM, CNN-GRU, CNN-Transformer, CoAtNet, ViT, LSTM
    ├── training/            # Train/validate/test loops, callbacks, factories, IO
    ├── evaluation/          # Metrics, PR/F1 curves, plots, weight-loading evaluator
    └── utils/
```

---

## Installation

```bash
pip install -e .
```

---

## Quick start

The end-to-end pipeline for one currency pair (using EUR/USD as the example) is five commands:

```bash
# 1. Find the optimal clustering condition
python -m scripts.run_elbow_search --csv rawdata/eurusd1h_raw.csv

# 2. Cluster the windows with the chosen (W, K)
python -m scripts.run_clustering --csv rawdata/eurusd1h_raw.csv \
    --symbol EURUSD --window-size 48 --n-clusters 2

# 3. Project each window into GASF / GADF / RP images
python -m scripts.run_feature_projection \
    --clustered-csv clustered_data/clustered_EURUSD_2cls.csv \
    --output-root datasets/EURUSD

# 4. Serialize into NPZ, then train MFCT-Net
python -m scripts.run_serialization --num-features multi \
    --dataset datasets/EURUSD --path datasets/EURUSD_2cls.npz

python -m scripts.train --model mfct_net --dataset datasets/EURUSD_2cls.npz \
    --num-features 3 --epochs 100 --early-stopping

# 5. Evaluate a saved checkpoint
python -m scripts.evaluate --model mfct_net \
    --weight weights/<timestamp>.pt --dataset datasets/EURUSD_2cls.npz \
    --num-features 3
```

Per-pair thesis-reported conditions: `(48, 2)` for EUR/USD and USD/JPY, `(72, 2)` for GBP/USD, `(96, 2)` for USD/CAD.

### Baselines and ablations

```bash
# Triple Barrier Labeling baseline
python -m scripts.run_tblm --input-csv rawdata/eurusd1h_raw.csv \
    --output-csv tblmdata/eurusd1h_raw_tblm.csv

# Gradient boosting (xgboost / lgbm / catboost)
python -m scripts.train_boosting \
    --csv clustered_data/clustered_EURUSD_2cls.csv --model xgboost

# 1-D LSTM baseline
python -m scripts.train_lstm --csv clustered_data/clustered_EURUSD_2cls.csv

# Single- or double-feature MFCT-Net
python -m scripts.train --model mfct_net_singlefeature --num-features 1 ...
python -m scripts.train --model mfct_net_doublefeatures --num-features 2 ...
```

---

## Figures and plots

`notebooks/figures.ipynb` reproduces the paper's figures. The reusable helpers it calls live in:

- `mfctnet.evaluation.plots` — learning curves, confusion matrix, cluster distribution, t-SNE, elbow, score distributions, LR schedule.
- `mfctnet.evaluation.curves` — PR curve, F1-threshold curve, average precision.

---

## Citation

> Lee, Geon-Hee. *A Clustering-Based Feature Projection and Multi-Feature Fusion Deep Learning for Financial Time Series Classification.* M.S. Thesis, Department of Artificial Intelligence, The Graduate School, Sejong University, 2026.

**Keywords:** FX market, time-series classification, pseudo-labeling, feature projection, multi-feature fusion, deep learning.

---

## License

Released under the terms in [LICENSE](LICENSE).
