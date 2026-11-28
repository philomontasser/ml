# Machine Learning Coursework - KH6001CMD

Unsupervised discovery of acoustic song archetypes in a personal Spotify library,
followed by supervised classification of those archetypes.

Module: KH6006CEM Machine Learning & Related Applications - Assignment Brief 2025/26
Module code: KH6001CMD
Lecturer: Dr. Batoul Haidar

## Dataset

The dataset was collected from this public Spotify playlist(the accountowning the spotify secrets has to be the creator of the playlist):

- https://open.spotify.com/playlist/4xQBCQxfif0nPTix7tuyXU

Track IDs were read from the playlists with `spotipy` (`get_playlists_track_ids.py`)
and their audio features were retrieved from the ReccoBeats API
(`https://api.reccobeats.com/v1/audio-features`, `get_track_features.py`).

| File | Rows | Description |
| --- | --- | --- |
| `features.csv` | 3,950 | Raw audio features for every collected track |
| `features_personalised.csv` | 1,579 | Personalised subsample used for all reported results |
| `features_clustered.csv` | 1,579 | Subsample with the fitted cluster assignment and medoid label |

Each track has nine continuous audio features (`acousticness`, `danceability`,
`energy`, `instrumentalness`, `liveness`, `loudness`, `speechiness`, `tempo`,
`valence`) plus `key` and `mode`.

### Personalised subsample

The brief requires a deterministic subsample built from the TKH Student ID. The
seed is `202300017` (the student ID) and the subsample is a 40% stratified sample
of `key` x `mode`, so the musical distribution of the full dataset is preserved.
The subsample contains 1,579 tracks (the brief requires at least 1,000) and is
written to `features_personalised.csv`. Every metric reported here and in the
report is computed on this subsample, not on the full dataset.

## Pipeline

1. Load the raw features and index the tracks by `id`.
2. Check for missing values (one incomplete row is dropped) and duplicates (none).
3. Decode `key` and `mode` into readable labels.
4. Drop `href`, `isrc` and `danceability`, keeping the features that describe the music.
5. Exploratory data analysis and visualisation.
6. Draw the personalised, student-ID-seeded subsample.
7. Detect outliers with the IQR rule. They are reported but **not removed or capped**,
   because the dataset is a curated personal library in which extreme values are
   genuine recordings rather than measurement errors.
8. Label-encode the categorical columns and standardise the eight continuous features.
9. Fit a Bayesian Gaussian Mixture model (17 components, 11 active) to discover the
   acoustic archetypes and assign each track its most probable active component.
10. Train a Random Forest and a Logistic Regression to reproduce the cluster
    assignment, tuning both with Grid Search and evaluating with 5-fold stratified
    cross-validation and a held-out test set.
11. Reproduce an independent generative-AI solution (KMeans with a
    silhouette-selected `k`, plus three classifiers) and compare it with the tuned
    models on the same subsample. The prompt and the verbatim response are in
    `appendix_c_ai_log.md`.

## Results

| Model | CV F1-macro | Test accuracy | Test F1-macro |
| --- | --- | --- | --- |
| Random Forest | 0.7103 +/- 0.0111 | 0.8924 | 0.7104 |
| Logistic Regression | 0.8104 +/- 0.0455 | 0.8987 | 0.8030 |

Logistic Regression generalises better than the Random Forest. This is expected:
the clusters are defined by a Gaussian mixture, so their decision boundaries are
close to linear. Accuracy is high for both models because two clusters hold most of
the tracks, while macro-F1 is pulled down by the four very small clusters
(15-32 tracks), where a handful of test samples dominate the score.

Metrics are stored in `results/model_comparison.csv`; the confusion matrices, the
cross-validation comparison and the Random Forest feature importances are stored in
`figures/`.

### AI baseline

An independent generative AI was given the same problem and dataset description
but no access to this notebook. Its answer (logged in `appendix_c_ai_log.md`)
proposes a different pipeline: cyclic encoding of `key`, KMeans with `k` chosen
by silhouette, and three classifiers. It is reproduced on the same 1,579-track
subsample.

**Clustering against clustering.** The like-for-like comparison is how the two
methods group the songs, not how well a classifier reproduces either labelling:

| Measure | Ours (BGMM, 11 clusters) | AI (KMeans, 2 clusters) |
| --- | --- | --- |
| Silhouette, own feature space | 0.0125 (8 features) | 0.1960 (12 features) |
| Silhouette, shared 8-feature space | 0.0125 | 0.2536 |
| Adjusted Rand Index vs the other solution | 0.1648 | 0.1648 |
| Normalised Mutual Information | 0.1716 | 0.1716 |

The two partitions overlap only weakly, so the AI's two-way split cuts across
our archetypes rather than reproducing them. Its silhouette is far higher, but
silhouette falls as `k` grows, so a two-cluster solution is not a fair
like-for-like win against an eleven-cluster one.

**Classifier comparison (secondary).** The AI's three classifiers were also
trained on our cluster labels with our split, which isolates its modelling
choices from its easier target:

| Pipeline | Target | Best model | Test F1-macro |
| --- | --- | --- | --- |
| Ours | 11 BGMM clusters | Logistic Regression | 0.8030 |
| AI models, our target | 11 BGMM clusters | Logistic Regression | 0.8128 |
| AI end-to-end | its own `k = 2` labels | Logistic Regression | 0.9816 |

Its wider hyper-parameter space (class weighting, a wider `C` grid) slightly
improves Logistic Regression, and its Random Forest reaches 0.7804 against our
0.7104. Full results are in `results/ai_clustering_comparison.csv`,
`results/ai_cluster_contingency.csv`, `results/ai_baseline_comparison.csv`,
`figures/cluster_comparison_pca.png` and `figures/ai_baseline_comparison.png`.

## Repository layout

```
ml_notebook.ipynb          Full analysis: EDA, pre-processing, clustering, models, evaluation
get_playlists_track_ids.py Collects track IDs from the playlists in playlists.txt
get_track_features.py      Retrieves audio features for songs.txt from the ReccoBeats API
features.csv               Raw dataset
features_personalised.csv  Student-ID-seeded subsample used for all results
features_clustered.csv     Subsample with cluster assignment (written by the notebook)
figures/                   EDA, confusion matrices, CV comparison, importances, cluster comparison
results/                   Model/AI comparisons, cluster profiles and contingency, grid searches
appendix_c_ai_log.md       Appendix C: full AI prompt and verbatim response
appendix_b_notebook_code.md Appendix B: complete notebook code as text
requirements.txt           Pinned dependencies
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

jupyter notebook ml_notebook.ipynb   # run all cells, top to bottom
```

Running the notebook writes `features_personalised.csv`, `features_clustered.csv`,
`results/model_comparison.csv`, the AI comparison tables and the figures in `figures/`.
Re-collecting the raw data requires a `.env` file containing
`SPOTIPY_CLIENT_ID` and `SPOTIPY_CLIENT_SECRET`; credentials are not committed.

## Limitations

- **Selection bias.** The tracks come from the author's own playlists, so the sample
  reflects one listener's taste rather than a representative population of music.
  The clusters and the reported metrics are therefore only valid for this library.
- **Cluster labels are not an external ground truth.** The supervised models predict
  labels derived from the same eight features that are used as their input, so they
  measure how separable the discovered clusters are rather than predicting an
  independent real-world outcome.
- **Fitting order.** The scaler and the mixture model are fitted on the whole
  subsample before the train/test split, so the test set influences the cluster
  definition.
- **Small clusters.** Four clusters contain between 15 and 32 tracks; their per-class
  metrics are unstable.
- **Feature provenance.** Audio features are algorithmic estimates from the ReccoBeats
  API, not measured properties of the recordings.

## License

Apache License 2.0 - see `LICENSE`.
