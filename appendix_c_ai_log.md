# Appendix C - AI Interaction Log

The prompt below was given to a generative AI tool (an independent model session with no access to this project's code, notebook or results). Its response is reproduced verbatim.

## Prompt

I'm doing a machine learning coursework project on a personal Spotify music library. I have a dataset of 3,950 tracks with these columns:

- id: Spotify track id (string)
- href: Spotify URL (string)
- isrc: recording code (string)
- acousticness: 0-1
- danceability: 0-1
- energy: 0-1
- instrumentalness: 0-1
- key: pitch class, 0-11
- liveness: 0-1
- loudness: dB, negative
- mode: 0 = minor, 1 = major
- speechiness: 0-1
- tempo: BPM
- valence: 0-1

One row has missing values.

My goal is to discover "song archetypes" - groups of tracks that sound similar - and then build supervised models that can assign a track to its archetype. I need to demonstrate pre-processing, an unsupervised method, at least two supervised classifiers, hyperparameter tuning, cross-validation, confusion matrices and appropriate evaluation metrics. Python 3 and scikit-learn only.

Please give me a complete, runnable solution: explain your pre-processing choices, how you choose the number of clusters, which models you use and why, how you tune them, and how you evaluate them. Include the full Python code and be explicit about any assumptions you make about the data.

## Response

# Song Archetypes from a Personal Spotify Library

A complete, runnable scikit-learn pipeline that (1) cleans the audio-feature table, (2) discovers "song archetypes" with KMeans, and (3) trains and tunes three supervised classifiers that assign a track to its archetype, with proper cross-validation, confusion matrices and evaluation metrics.

All modelling uses scikit-learn. `pandas`/`numpy` are used only to load and tabulate data (they ship with any scientific Python install), and `matplotlib` is optional, purely for figures.

---

## 1. Assumptions made about the data

These are stated up front because they determine several preprocessing choices. The code prints a warning whenever one of them is violated.

1. **Schema.** The CSV has exactly the columns listed (`id, href, isrc, acousticness, danceability, energy, instrumentalness, key, liveness, loudness, mode, speechiness, tempo, valence`). Extra columns are ignored; an unnamed pandas index column (`Unnamed: 0`) is dropped automatically.
2. **Identifiers.** `id` uniquely identifies a track. Duplicate `id` rows (re-exports, playlist duplicates) are removed, keeping the first. `href` and `isrc` are also identifiers and carry no acoustic information.
3. **Missing data.** The single incomplete row is missing *audio features*, not identifiers, and the missingness is unrelated to the track's sound (MCAR). With 1 row in 3,950 (0.025 %) listwise deletion cannot bias the result, so the row is dropped. If missingness were systematic, the alternative is median imputation inside the modelling `Pipeline` (a one-line change, shown in a comment in the code).
4. **Ranges.** Features follow Spotify's documented ranges: the `0–1` features are proportions, `loudness` is dB and non-positive, `tempo` is BPM, `key` is a pitch class `0–11` with `0 = C`, and `mode` is `0 = minor, 1 = major`. Out-of-range values are reported but not silently altered.
5. **Independence.** Each row is an independent track. No artist, album, playlist or timestamp information is used, so there is no group structure to leak across a train/test split. If you later add artist IDs, split by artist, not by track.
6. **Archetypes are a construct, not ground truth.** KMeans labels are a *description* of the library, not an external fact. This matters for how the supervised results are interpreted (Section 6).
7. **Reproducibility.** `random_state=42` everywhere. Exact numbers can shift slightly across scikit-learn versions or BLAS builds.

---

## 2. Pre-processing: what is done and why

| Step | Choice | Reason |
|---|---|---|
| Drop `id`, `href`, `isrc` | Excluded from the feature matrix | High-cardinality identifiers. In clustering they add meaningless distances; in classification they would be pure leakage. They are kept in the output CSV for joining back to Spotify. |
| Duplicates | `drop_duplicates(subset="id")` | The same track appearing twice would double-count it and can inflate a cluster. |
| Missing row | Listwise deletion (1 row) | Negligible loss, avoids inventing values that would distort centroid estimates. Median imputation is the documented alternative. |
| Musical `key` | Cyclical encoding: `key_sin = sin(2πk/12)`, `key_cos = cos(2πk/12)` | Key is circular: C (0) and B (11) are one semitone apart, but as a raw number they are 11 units apart. Treating key as ordinal would force a false distance and make KMeans split the circle at an arbitrary point. Two coordinates preserve adjacency without adding 12 sparse one-hot columns. |
| `mode` | Kept as `0/1`, then standardised | Binary major/minor is genuinely informative for mood and is naturally two-valued; no encoding needed. |
| `loudness` | Kept in dB, then standardised | dB is already an interval scale and roughly symmetric; no transform required. |
| `tempo` | Kept in BPM, then standardised | Roughly bell-shaped in real libraries; standardisation is sufficient. |
| Skewed proportions (`instrumentalness`, `speechiness`) | Kept as-is (optional `log1p` in extensions) | These are strongly zero-inflated. KMeans will tend to separate "exactly zero" from "non-zero", which is often musically meaningful. A `log1p` sensitivity check is suggested in Section 9. |
| Scaling | `StandardScaler` (zero mean, unit variance) | **Essential.** KMeans minimises Euclidean distance, and `loudness` spans roughly −60…0 while `acousticness` spans 0…1. Without scaling, loudness alone would dominate every distance and the clusters would be a loudness sort. Standardisation gives every feature equal prior influence. `MinMaxScaler` was rejected because it is driven by extremes; `RobustScaler` is a reasonable alternative if the library has heavy outliers. |
| Outliers | Not removed, only reported | The features are bounded by the API, and "unusual" tracks (e.g. a 200 BPM outlier) are legitimately part of a personal library. Removing them would change the archetypes the user is trying to discover. |

The result is a `3,949 × 12` matrix (`mode`, `key_sin`, `key_cos`, plus the nine continuous features). No dimensionality reduction is applied before clustering: 12 dimensions is small, and clustering in the original standardised space keeps the centroids interpretable. PCA is used only to draw a 2-D picture.

---

## 3. Unsupervised method and choosing the number of clusters

**Why KMeans.** The task is to partition tracks into a small number of similarly-sounding groups. KMeans is the natural baseline: it is fast at this size, its centroids are directly interpretable as "typical track" profiles, and it scales to new data. Its assumptions (roughly spherical, similarly sized clusters in standardised space) are a limitation, not a hidden one — Gaussian mixtures, agglomerative clustering and HDBSCAN are discussed as alternatives in Section 9.

**Choosing *k*.** The code scans `k = 2…10` and records four diagnostics for each:

- **Inertia** (within-cluster sum of squares) — the elbow curve. Always decreases with `k`, so it is only suggestive.
- **Silhouette score** — for each point, `(b − a) / max(a, b)`, where `a` is the mean distance to its own cluster and `b` the mean distance to the nearest other cluster. Averaged over tracks, it rewards compact, well-separated clusters and is the **primary selection criterion**. Values for audio features are usually modest (roughly 0.1–0.3); this is normal, because musical style is a continuum, not a set of separated blobs.
- **Calinski–Harabasz** and **Davies–Bouldin** — secondary sanity checks on between- vs within-cluster dispersion.
- **Minimum cluster share** — a guard against degenerate solutions. A `k` that produces a 0.5 % "cluster" of 20 odd tracks is not a useful archetype, even if its silhouette is high.

The selection rule is therefore: *among `k` where every cluster holds at least 3 % of the library, take the largest silhouette.* The elbow, CH and DB columns are printed alongside so the choice can be defended in the report rather than presented as a black box.

**Stability check.** Because `k` is chosen from data, the chosen partition is refitted with five different random seeds and the pairwise **Adjusted Rand Index (ARI)** is reported. ARI is 1 for identical partitions and about 0 for chance agreement; a mean above roughly 0.8 means the archetypes are not an artefact of one initialisation. The final model uses `n_init=50` for a stable solution.

**Naming the archetypes.** Cluster centroids are mapped back to original units (`inverse_transform`), tabulated with counts, and each cluster is described by its two largest standardised deviations from the library mean, e.g. *"C1 (high energy, loud)"* or *"C3 (acoustic, slow tempo)"*. These names are cosmetic; the profile table (`cluster_profiles.csv`) is the evidence, and the student should rename clusters to match their own musical judgement.

---

## 4. Supervised models and why

Three classifiers are compared, all wrapped in a `Pipeline` with their own `StandardScaler`. Refitting the scaler inside each CV fold is what prevents preprocessing leakage — the global scaler used for clustering is never reused for the supervised evaluation.

| Model | Why it is included | What it contributes |
|---|---|---|
| **Multinomial logistic regression** | Linear, fast, well-understood, regularised by `C`. | A strong, interpretable baseline. Its coefficients show which features push a track toward which archetype. If a nonlinear model cannot beat it, the extra complexity is not justified. |
| **Random forest** | Captures thresholds and feature interactions (e.g. "acoustic **and** quiet"), needs no scaling, gives feature importances. | Usually the best or near-best model on tabular audio features, and its importances support the discussion of what defines each archetype. |
| **Histogram gradient boosting** | Boosted trees, strong tabular performance, very fast on 3,950 rows. | A second, differently-biased nonlinear model. Agreement between RF and HGB is evidence that the result is not an artefact of one algorithm. |

Deliberately **not** used: k-NN (distance concentration in 12 dimensions, slow at inference, no interpretable model), and SVM (competitive but requires probability calibration and is harder to explain in a coursework report).

**Label source and the honest caveat.** The labels `y` are the KMeans assignments. The classifiers are therefore learning *the partition function*, not an external truth. This is a legitimate exercise — a trained classifier can label new tracks without re-running clustering, and it reveals which features actually drive the archetypes — but test accuracy must not be read as "the model discovered the true genres". Section 6 discusses this in detail.

---

## 5. Tuning, cross-validation and evaluation

**Protocol.**

1. Stratified 80/20 train/test split (stratified so every archetype appears in both parts).
2. On the training 80 %, `GridSearchCV` with **5-fold `StratifiedKFold`**, `scoring="f1_macro"`, refitting the best configuration on the full training set.
3. Fold-level scores for the tuned model are also collected with `cross_validate`, so the report can show mean ± standard deviation rather than a single number.
4. The untouched 20 % test set is scored **once** per model and produces the confusion matrix.

Macro-F1 is the tuning metric because the archetypes will not be exactly equal in size, and macro-F1 weights every archetype equally — a model that ignores a small archetype is penalised. Accuracy alone would let a model win by predicting only the two largest clusters.

**Search grids.**

- Logistic regression: `C ∈ {0.01, 0.1, 1, 10, 100}`, `class_weight ∈ {None, "balanced"}`. `C` controls the strength of L2 regularisation; the balanced option tests whether reweighting helps the smaller archetypes.
- Random forest: `n_estimators ∈ {300, 600}`, `max_depth ∈ {None, 16}`, `min_samples_leaf ∈ {1, 3}`, `max_features = "sqrt"`, `class_weight ∈ {None, "balanced_subsample"}`. Depth and leaf size control overfitting; `max_features` decorrelates the trees.
- Histogram gradient boosting: `learning_rate ∈ {0.05, 0.1}`, `max_iter ∈ {200, 400}`, `max_leaf_nodes ∈ {15, 31}`, `l2_regularization ∈ {0, 1}`. Learning rate and iteration count trade off against each other; leaf count and L2 control model complexity.

**Metrics and why each is reported.**

| Metric | What it measures | Why it is included |
|---|---|---|
| Accuracy | Overall fraction correct | Familiar and comparable with other coursework, but misleading under class imbalance, so never used alone. |
| Balanced accuracy | Mean per-class recall | Treats every archetype equally; exposes a model that sacrifices a small cluster. |
| Macro-F1 | Unweighted mean of per-class F1 | The primary metric and the tuning objective; balances precision and recall per archetype. |
| Weighted F1 | F1 weighted by class frequency | Answers the practical question "how well does this label my library overall?" |
| Cohen's κ | Agreement corrected for chance | Guards against a high score that is merely the base rate of a dominant cluster. |
| Per-class precision/recall/F1 | Class-specific performance | Shows *which* archetypes are confused, not just that some are. |
| Confusion matrix (counts + row-normalised) | Full error structure | The row-normalised version makes per-archetype recall directly readable. |

An optional extension is macro one-vs-rest ROC-AUC, which requires `predict_proba` and is useful if the report needs a threshold-free ranking measure.

**Expected outcome, and how to read it.** Because the labels are a deterministic function of the same features, a flexible classifier should recover them well — expect a high macro-F1, plausibly in the 0.85–0.95 range, with logistic regression slightly behind the tree ensembles. That is the correct result for this task: it demonstrates that the archetype definition is learnable. It is *not* evidence that the archetypes are "real". The report should present the clustering diagnostics (silhouette, ARI, profile table) as the evidence for the archetypes, and the classifier scores as the evidence that they can be assigned automatically.

---

## 6. The circularity issue (worth marks in the write-up)

Using KMeans labels as `y` and then predicting them from the same features is intentionally circular. It is not a bug, but it must be described honestly:

- The supervised task is **"reproduce the archetype assignment"**, not "predict genre".
- High accuracy shows the partition is *consistent and learnable*; it does not show the partition is *valid*.
- Validity comes from elsewhere: silhouette and stability, the interpretability of the centroid profiles, and whether the named archetypes match the listener's intuition.
- A useful additional check is to cluster a bootstrap sample, refit the classifier, and measure ARI between the two partitions — if the archetypes are stable, the classifier will reproduce them on new data too.
- If genuinely new tracks are labelled later, the classifier is the right tool: it assigns an archetype without re-running clustering, and it will flag ambiguous tracks through low predicted probabilities.

Stating this explicitly turns a potential weakness into a demonstration of methodological awareness.

---

## 7. Full code

Save as `spotify_archetypes.py`, put the CSV next to it (or pass `--data`), and run:

```bash
pip install numpy pandas scikit-learn matplotlib
python spotify_archetypes.py --data spotify_tracks.csv --outdir outputs
```

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spotify_archetypes.py
=====================

End-to-end coursework pipeline for discovering "song archetypes" in a personal
Spotify library and learning to assign tracks to those archetypes.

Pipeline
--------
1. Load + clean the CSV: drop identifier columns, de-duplicate, drop rows with
   missing audio features, encode musical key cyclically.
2. Standardise the features (essential before any distance-based method).
3. Scan k = 2..10 with KMeans; choose k by silhouette score subject to a
   minimum cluster size; check stability with Adjusted Rand Index over seeds.
4. Fit the final KMeans, profile centroids in original units, name archetypes.
5. Train three classifiers (multinomial logistic regression, random forest,
   histogram gradient boosting) to predict the archetype from audio features.
6. Tune each with GridSearchCV (5-fold stratified CV, macro-F1), report
   fold-level CV scores, then evaluate once on a held-out 20% test set using
   accuracy, balanced accuracy, macro/weighted F1, Cohen's kappa, a per-class
   report and confusion matrices.

Usage
-----
    python spotify_archetypes.py --data spotify_tracks.csv --outdir outputs

Dependencies: numpy, pandas, scikit-learn (matplotlib optional, for figures).
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    make_scorer,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # matplotlib is optional
    HAS_MPL = False

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
# Columns that are identifiers, not acoustics.
ID_COLS = ["id", "href", "isrc"]

# Features in their original units, used for profiling and naming.
BASE_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "mode",
    "speechiness",
    "tempo",
    "valence",
]

# Features actually fed to the models: `key` is replaced by two cyclical
# coordinates so that 0 (C) and 11 (B) are adjacent, not 11 units apart.
FEATURES = BASE_FEATURES + ["key_sin", "key_cos"]

DISPLAY = {
    "acousticness": "acousticness",
    "danceability": "danceability",
    "energy": "energy",
    "instrumentalness": "instrumentalness",
    "liveness": "liveness",
    "loudness": "loudness",
    "mode": "major mode",
    "speechiness": "speechiness",
    "tempo": "tempo",
    "valence": "valence",
}

# Human-readable direction phrases used when naming clusters.
PHRASES = {
    ("loudness", "high"): "loud",
    ("loudness", "low"): "quiet",
    ("tempo", "high"): "fast tempo",
    ("tempo", "low"): "slow tempo",
    ("acousticness", "high"): "acoustic",
    ("acousticness", "low"): "produced/electronic",
    ("instrumentalness", "high"): "instrumental",
    ("instrumentalness", "low"): "vocal",
    ("energy", "high"): "high energy",
    ("energy", "low"): "low energy",
    ("danceability", "high"): "danceable",
    ("danceability", "low"): "undanceable",
    ("valence", "high"): "upbeat",
    ("valence", "low"): "melancholic",
    ("speechiness", "high"): "spoken word",
    ("speechiness", "low"): "non-spoken",
    ("liveness", "high"): "live-sounding",
    ("liveness", "low"): "studio-sounding",
}

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
    "kappa": make_scorer(cohen_kappa_score),
}


# ---------------------------------------------------------------------------
# 1. Loading and cleaning
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Read the CSV, drop identifiers/duplicates, encode key, drop NaNs."""
    df = pd.read_csv(path)

    # Drop a stray pandas index column if the CSV was written with index=True.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    required = set(BASE_FEATURES) | {"key", "id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    n0 = len(df)
    df = df.drop_duplicates(subset="id", keep="first").copy()
    if len(df) < n0:
        print(f"[clean] removed {n0 - len(df)} duplicate track id(s)")

    # Musical key is circular: 0 and 11 are one semitone apart.
    df["key_sin"] = np.sin(2.0 * np.pi * df["key"] / 12.0)
    df["key_cos"] = np.cos(2.0 * np.pi * df["key"] / 12.0)

    n1 = len(df)
    # Listwise deletion of the (single) incomplete row.
    # Alternative if missingness were systematic:
    #   from sklearn.impute import SimpleImputer
    #   and put SimpleImputer(strategy="median") at the start of each Pipeline.
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    dropped = n1 - len(df)
    if dropped:
        print(
            f"[clean] dropped {dropped} row(s) with missing audio features "
            f"({dropped / n1:.3%} of the library)"
        )
    return df


def check_ranges(df: pd.DataFrame) -> None:
    """Warn (do not silently alter) if values fall outside documented ranges."""
    unit = [
        "acousticness",
        "danceability",
        "energy",
        "instrumentalness",
        "liveness",
        "speechiness",
        "valence",
    ]
    for col in unit:
        lo, hi = float(df[col].min()), float(df[col].max())
        if lo < 0.0 or hi > 1.0:
            print(f"[check] {col} outside [0,1]: min={lo:.3f}, max={hi:.3f}")
    if df["key"].min() < 0 or df["key"].max() > 11:
        print("[check] key outside 0..11")
    if not df["mode"].isin([0, 1]).all():
        print("[check] mode has values other than 0/1")
    if (df["loudness"] > 0).any():
        print("[check] loudness has positive values (expected dB <= 0)")


# ---------------------------------------------------------------------------
# 2. Choosing k
# ---------------------------------------------------------------------------
def scan_k(X_scaled: np.ndarray, k_values, seed: int = SEED) -> pd.DataFrame:
    """Fit KMeans for each k and record internal validation diagnostics."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sizes = np.bincount(labels, minlength=k)
        row = {
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X_scaled, labels),
            "calinski_harabasz": calinski_harabasz_score(X_scaled, labels),
            "davies_bouldin": davies_bouldin_score(X_scaled, labels),
            "min_cluster_share": sizes.min() / sizes.sum(),
            "max_cluster_share": sizes.max() / sizes.sum(),
        }
        rows.append(row)
        print(
            f"[k] k={k:2d}  silhouette={row['silhouette']:.3f}  "
            f"inertia={row['inertia']:.0f}  min share={row['min_cluster_share']:.1%}"
        )
    return pd.DataFrame(rows)


def select_k(scan: pd.DataFrame, min_share: float = 0.03) -> int:
    """Largest silhouette among k with no cluster below `min_share`."""
    eligible = scan[scan["min_cluster_share"] >= min_share]
    if eligible.empty:
        eligible = scan
    best = eligible.sort_values("silhouette", ascending=False).iloc[0]
    return int(best["k"])


def cluster_stability(
    X_scaled: np.ndarray, k: int, n_runs: int = 5, seed: int = SEED
) -> tuple[float, float]:
    """Mean and minimum pairwise ARI across KMeans runs with different seeds."""
    runs = []
    for r in range(n_runs):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed + r)
        runs.append(km.fit_predict(X_scaled))
    scores = [
        adjusted_rand_score(runs[i], runs[j])
        for i in range(n_runs)
        for j in range(i + 1, n_runs)
    ]
    return float(np.mean(scores)), float(np.min(scores))


def fit_final_clusters(X_scaled: np.ndarray, k: int, seed: int = SEED):
    km = KMeans(n_clusters=k, n_init=50, random_state=seed)
    labels = km.fit_predict(X_scaled)
    return km, labels


# ---------------------------------------------------------------------------
# 3. Profiling and naming archetypes
# ---------------------------------------------------------------------------
def build_profiles(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Cluster sizes plus mean of every feature in original units."""
    k = int(labels.max()) + 1
    prof = df.assign(cluster=labels).groupby("cluster")[BASE_FEATURES].mean()
    counts = (
        pd.Series(labels)
        .value_counts()
        .reindex(range(k), fill_value=0)
        .sort_index()
    )
    prof.insert(0, "n_tracks", counts.values)
    prof.insert(1, "share", (counts.values / counts.sum()).round(3))
    return prof


def describe_cluster(row: pd.Series, mu: pd.Series, sd: pd.Series, top_n: int = 2) -> str:
    """Name a cluster from its two largest standardised deviations."""
    z = ((row - mu) / sd).dropna()
    order = z.abs().sort_values(ascending=False).index
    phrases = []
    for feat in order:
        if len(phrases) >= top_n:
            break
        direction = "high" if z[feat] > 0 else "low"
        if feat == "mode":
            phrases.append("major" if row[feat] >= 0.5 else "minor")
            continue
        phrases.append(
            PHRASES.get((feat, direction), f"{direction} {DISPLAY.get(feat, feat)}")
        )
    return ", ".join(phrases)


def name_clusters(profiles: pd.DataFrame, df: pd.DataFrame) -> dict[int, str]:
    mu = df[BASE_FEATURES].mean()
    sd = df[BASE_FEATURES].std(ddof=0).replace(0.0, 1.0)
    names = {}
    for c in profiles.index:
        desc = describe_cluster(profiles.loc[c, BASE_FEATURES], mu, sd)
        names[int(c)] = f"C{int(c)} ({desc})"
    return names


# ---------------------------------------------------------------------------
# 4. Figures (optional)
# ---------------------------------------------------------------------------
def plot_k_scan(scan: pd.DataFrame, best_k: int, path: str) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(scan["k"], scan["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Inertia (within-cluster SSE)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(scan["k"], scan["silhouette"], "s--", color="tab:orange")
    ax2.set_ylabel("Mean silhouette", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.axvline(best_k, color="grey", linestyle=":", label=f"chosen k = {best_k}")
    ax1.set_title("Choosing k: elbow and silhouette")
    ax1.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(
    X_scaled: np.ndarray, labels: np.ndarray, names: dict[int, str], path: str
) -> None:
    pcs = PCA(n_components=2, random_state=SEED).fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in np.unique(labels):
        mask = labels == c
        ax.scatter(pcs[mask, 0], pcs[mask, 1], s=12, alpha=0.6, label=names[int(c)])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("KMeans archetypes in PCA space (2-D projection)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, label_ids: list[int], title: str, path: str) -> None:
    display_labels = [f"C{l}" for l in label_ids]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
        ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
    )
    axes[0].set_title(f"{title} — counts")

    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    ConfusionMatrixDisplay(cm_norm, display_labels=display_labels).plot(
        ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f"
    )
    axes[1].set_title(f"{title} — row-normalised (recall)")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(results))
    ax.bar(
        x,
        results["cv_f1_macro_mean"],
        yerr=results["cv_f1_macro_std"],
        capsize=6,
        color="tab:blue",
        alpha=0.85,
        label="5-fold CV on training set",
    )
    ax.scatter(x, results["f1_macro"], color="tab:red", zorder=3, label="held-out test set")
    ax.set_xticks(x)
    ax.set_xticklabels(results["model"], rotation=15, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.set_title("Classifier comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importances(estimator: Pipeline, feature_names: list[str], path: str) -> None:
    clf = estimator.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    imp = pd.Series(clf.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="tab:green")
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title("Random forest feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Supervised models
# ---------------------------------------------------------------------------
def make_estimators(seed: int = SEED) -> dict[str, tuple[Pipeline, dict]]:
    """Return {name: (pipeline, parameter grid)}.

    Every pipeline refits its own StandardScaler inside each CV fold, so the
    scaler fitted for clustering is never reused for supervised evaluation.
    """
    estimators: dict[str, tuple[Pipeline, dict]] = {}

    estimators["LogisticRegression"] = (
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
            ]
        ),
        {
            "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "clf__class_weight": [None, "balanced"],
        },
    )

    estimators["RandomForest"] = (
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(random_state=seed, n_jobs=1)),
            ]
        ),
        {
            "clf__n_estimators": [300, 600],
            "clf__max_depth": [None, 16],
            "clf__min_samples_leaf": [1, 3],
            "clf__max_features": ["sqrt"],
            "clf__class_weight": [None, "balanced_subsample"],
        },
    )

    estimators["HistGradientBoosting"] = (
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", HistGradientBoostingClassifier(random_state=seed)),
            ]
        ),
        {
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_iter": [200, 400],
            "clf__max_leaf_nodes": [15, 31],
            "clf__l2_regularization": [0.0, 1.0],
        },
    )

    return estimators


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="spotify_tracks.csv", help="path to the CSV export")
    parser.add_argument("--outdir", default="outputs", help="directory for figures and tables")
    parser.add_argument("--k", type=int, default=None, help="force the number of archetypes")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    make_plots = HAS_MPL and not args.no_plots
    if not HAS_MPL:
        print("[warn] matplotlib not available — figures will be skipped")

    # -- 1. clean -----------------------------------------------------------
    print("=" * 70)
    print("1. Load and clean")
    print("=" * 70)
    df = load_data(args.data)
    check_ranges(df)
    print(f"[data] {len(df)} tracks x {len(FEATURES)} model features")

    X = df[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # -- 2. choose k --------------------------------------------------------
    print()
    print("=" * 70)
    print("2. Choose k")
    print("=" * 70)
    scan = scan_k(X_scaled, range(2, 11))
    scan.to_csv(os.path.join(args.outdir, "k_selection.csv"), index=False)

    k = args.k if args.k is not None else select_k(scan)
    if k < 2:
        raise ValueError("k must be >= 2")
    print(f"[k] chosen k = {k}")

    ari_mean, ari_min = cluster_stability(X_scaled, k)
    print(f"[stability] mean pairwise ARI over 5 seeds = {ari_mean:.3f} (min {ari_min:.3f})")

    if make_plots:
        plot_k_scan(scan, k, os.path.join(args.outdir, "k_selection.png"))

    # -- 3. final clustering ------------------------------------------------
    print()
    print("=" * 70)
    print("3. Fit final clusters and profile archetypes")
    print("=" * 70)
    km, labels = fit_final_clusters(X_scaled, k)
    profiles = build_profiles(df, labels)
    names = name_clusters(profiles, df)

    for c in profiles.index:
        print(
            f"  {names[c]}  (n={profiles.loc[c, 'n_tracks']}, "
            f"{profiles.loc[c, 'share']:.1%})"
        )

    profiles_out = profiles.copy()
    profiles_out.insert(0, "archetype", [names[c] for c in profiles.index])
    profiles_out.to_csv(os.path.join(args.outdir, "cluster_profiles.csv"))

    labelled = df.copy()
    labelled["cluster"] = labels
    labelled["archetype"] = labelled["cluster"].map(names)
    labelled.to_csv(os.path.join(args.outdir, "tracks_with_archetypes.csv"), index=False)

    if make_plots:
        plot_pca(X_scaled, labels, names, os.path.join(args.outdir, "pca_clusters.png"))

    # -- 4. supervised learning --------------------------------------------
    print()
    print("=" * 70)
    print("4. Train and evaluate classifiers")
    print("=" * 70)
    y = labels
    counts = np.bincount(y, minlength=k)
    if counts.min() < 10:
        print(
            f"[warn] smallest archetype has only {counts.min()} tracks; "
            "stratified CV may be unstable — consider a smaller k"
        )

    X_clf = df[FEATURES]  # unscaled; each Pipeline scales inside its own folds
    X_train, X_test, y_train, y_test = train_test_split(
        X_clf, y, test_size=0.20, stratify=y, random_state=SEED
    )
    print(f"[split] train={len(X_train)}, test={len(X_test)}")

    label_ids = list(range(k))
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    fitted: dict[str, Pipeline] = {}

    for name, (pipeline, grid) in make_estimators().items():
        print(f"\n--- {name} ---")
        search = GridSearchCV(
            pipeline,
            grid,
            scoring="f1_macro",
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        fitted[name] = best
        print(f"[tune] best params: {search.best_params_}")
        print(f"[tune] best CV macro-F1: {search.best_score_:.4f}")

        # Fold-level scores for the tuned model (mean ± std for the report).
        cv = cross_validate(best, X_train, y_train, cv=inner_cv, scoring=SCORING, n_jobs=-1)

        y_pred = best.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=label_ids)
        report = classification_report(
            y_test, y_pred, labels=label_ids, digits=3, zero_division=0
        )
        print(report)

        with open(
            os.path.join(args.outdir, f"report_{name}.txt"), "w", encoding="utf-8"
        ) as fh:
            fh.write(f"model: {name}\n")
            fh.write(f"best_params: {search.best_params_}\n")
            fh.write(f"best_cv_macro_f1: {search.best_score_:.4f}\n\n")
            fh.write(report)

        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                "f1_macro": f1_score(y_test, y_pred, average="macro"),
                "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
                "cohen_kappa": cohen_kappa_score(y_test, y_pred),
                "cv_f1_macro_mean": cv["test_f1_macro"].mean(),
                "cv_f1_macro_std": cv["test_f1_macro"].std(),
                "best_params": json.dumps(search.best_params_),
            }
        )

        if make_plots:
            plot_confusion(
                cm, label_ids, name, os.path.join(args.outdir, f"confusion_{name}.png")
            )

    # -- 5. comparison ------------------------------------------------------
    results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    results.to_csv(os.path.join(args.outdir, "model_comparison.csv"), index=False)

    print()
    print("=" * 70)
    print("5. Model comparison (held-out test set)")
    print("=" * 70)
    print(results.drop(columns=["best_params"]).to_string(index=False))

    if make_plots:
        plot_model_comparison(results, os.path.join(args.outdir, "model_comparison.png"))
        rf = fitted.get("RandomForest")
        if rf is not None:
            plot_importances(rf, FEATURES, os.path.join(args.outdir, "rf_importances.png"))

    print(f"\n[done] outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
```

---

## 8. Outputs produced

Running the script writes to `outputs/`:

- `k_selection.csv` / `k_selection.png` — the elbow and silhouette scan used to justify `k`.
- `cluster_profiles.csv` — cluster sizes and mean feature values in original units; this is the table to quote when naming archetypes.
- `tracks_with_archetypes.csv` — the original library with `cluster` and `archetype` columns, ready for listening checks or a spreadsheet.
- `pca_clusters.png` — 2-D PCA projection coloured by archetype (for the report figure).
- `report_<model>.txt` — best hyperparameters and the full per-class precision/recall/F1 report.
- `confusion_<model>.png` — counts and row-normalised confusion matrices side by side.
- `model_comparison.csv` / `.png` — test metrics, CV mean ± std, and the best parameters for each model.
- `rf_importances.png` — random-forest feature importances, useful for discussing what defines each archetype.

Expected runtime is a couple of minutes on a normal laptop; the silhouette scan and the random-forest grid dominate.

---

## 9. Suggested extensions for extra marks

- **Nested cross-validation.** Wrap `GridSearchCV` in an outer 5-fold loop to get an unbiased estimate of the *tuning procedure*, not just the tuned model. The held-out test set already protects against over-optimism, but nested CV is the textbook answer.
- **Alternative clustering.** Compare KMeans with a Gaussian mixture (soft assignments, BIC for `k`), agglomerative Ward linkage, and HDBSCAN (which can leave tracks unassigned). Report ARI between methods — agreement is strong evidence for the archetypes.
- **Sensitivity analysis.** Re-run with `log1p` on `instrumentalness`/`speechiness`, with and without `key`, and with `RobustScaler`. If the archetypes survive, the conclusion is robust.
- **Probability-based triage.** Use `predict_proba` to flag tracks whose archetype is ambiguous (max probability below, say, 0.6) and inspect them by ear.
- **Dimensionality reduction before clustering.** Cluster on the first 5–6 principal components (≈ 90 % variance) and compare with clustering in the full space.
- **Class-imbalance handling.** If one archetype is much smaller, compare `class_weight="balanced"` with SMOTE-style oversampling inside an `imblearn` pipeline (noting that synthetic tracks are not real songs).
