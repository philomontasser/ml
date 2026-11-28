# Appendix B - Notebook Code

Complete source code of `ml_notebook.ipynb`, exported as text.

## Imports

### Cell 1

```python
import pandas
import numpy
import sklearn
import matplotlib
import matplotlib.pyplot
```

## Load Dataset

### Cell 3

```python
data = pandas.read_csv("features.csv")

data.head()
```

### Cell 4

```python
#start inexing using ids instead of pandas built-in indexing

data.set_index('id', inplace = True)

data.head()
```

## Check & Handle Dataset Issues

### Cell 6

```python
data.isna().sum()
```

### Cell 7

```python
missing = data[data.isnull().any(axis = 1)]

data.drop(missing.index, inplace = True)
```

### Cell 8

```python
print(data.duplicated().sum())

print(data.isna().sum())
```

## Formatting

### Cell 10

```python
data['mode'].dtype
```

### Cell 11

```python
mode_map = {1: 'major', 0: 'minor'}

data['mode'] = data['mode'].map(mode_map)
```

### Cell 12

```python
pitch_class_map = {-1: "Undetected", 0: "C", 1: "C#/Db", 2: "D", 3: "D#/Eb", 4: "E", 5: "F", 6: "F#/Gb", 7: "G", 8: "G#/Ab", 9: "A", 10: "A#/Bb", 11: "B"}

data['key'] = data['key'].map(pitch_class_map)
```

## Feature Selection

### Cell 14

```python
feature_selected_data = data.drop(['href', 'isrc', 'danceability'], axis = 1)

feature_selected_data.head()
```

## EDA

### Cell 16

```python
description = feature_selected_data.describe()

description
```

### Cell 17

```python
key_counts = feature_selected_data['key'].value_counts()

key_counts
```

### Cell 18

```python
mode_counts = feature_selected_data['mode'].value_counts()

mode_counts
```

## Visualization

### Cell 20

```python
import pathlib

pathlib.Path('figures').mkdir(exist_ok = True)

all_features = ['acousticness', 'energy', 'instrumentalness', 'liveness', 'speechiness', 'valence', 'loudness', 'tempo']

matplotlib.pyplot.figure(figsize=(16, 8))


for i, feature in enumerate(all_features):

    matplotlib.pyplot.subplot(2, 4, i + 1)

    matplotlib.pyplot.boxplot(feature_selected_data[feature], patch_artist=True, boxprops=dict(facecolor='lightblue', color='black'), medianprops=dict(color='darkblue', linewidth=1.5))

    matplotlib.pyplot.title(feature.capitalize())


    if feature == 'loudness':

        matplotlib.pyplot.ylabel('dB')

    elif feature == 'tempo':

        matplotlib.pyplot.ylabel('BPM')

    matplotlib.pyplot.grid(axis='y', linestyle='--', alpha=0.5)


matplotlib.pyplot.tight_layout()

matplotlib.pyplot.savefig('figures/feature_boxplots.png', dpi = 150)

matplotlib.pyplot.show()
```

### Cell 21

```python
key_mode_counts = feature_selected_data.groupby(['key', 'mode']).size().unstack(fill_value=0)

chromatic_order = ["C", "C#/Db", "D", "D#/Eb", "E", "F", "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"]

sorted_keys = [k for k in chromatic_order if k in key_mode_counts.index]

key_mode_counts = key_mode_counts.reindex(sorted_keys)

x_indexes = numpy.arange(len(sorted_keys))

bar_width = 0.35

matplotlib.pyplot.figure(figsize=(14, 6))

matplotlib.pyplot.bar(x_indexes - bar_width/2, key_mode_counts['major'], width=bar_width, label='Major', color='skyblue', edgecolor='black')

matplotlib.pyplot.bar(x_indexes + bar_width/2, key_mode_counts['minor'], width=bar_width, label='Minor', color='salmon', edgecolor='black')


matplotlib.pyplot.title('Distribution of Keys by Mode')

matplotlib.pyplot.xlabel('Key')

matplotlib.pyplot.ylabel('Count')

matplotlib.pyplot.xticks(x_indexes, sorted_keys, rotation=45)

matplotlib.pyplot.legend()


matplotlib.pyplot.tight_layout()

matplotlib.pyplot.savefig('figures/key_mode_distribution.png', dpi = 150)

matplotlib.pyplot.show()
```

## Correlation Matrix of Acoustic Features

### Cell 23

```python
correlation_matrix = feature_selected_data[all_features].corr()

matplotlib.pyplot.figure(figsize=(10, 8))
matplotlib.pyplot.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)

for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        matplotlib.pyplot.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}",
                               ha="center", va="center", color="black")

matplotlib.pyplot.title('Correlation Matrix of Audio Features')
matplotlib.pyplot.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45)
matplotlib.pyplot.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
matplotlib.pyplot.colorbar()
matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/correlation_matrix.png', dpi = 150)

matplotlib.pyplot.show()
```

### Cell 24

```python
# Personalised subsample: 40% of the cleaned data, stratified by key and mode,
# seeded with the TKH Student ID (202300017) so the sample is deterministic.

import sklearn.model_selection

stratify_by = feature_selected_data['key'].astype(str) + '_' + feature_selected_data['mode'].astype(str)

subsample_fraction, _ = sklearn.model_selection.train_test_split(feature_selected_data, train_size = 0.4, random_state = 202300017, stratify = stratify_by)

assert len(subsample_fraction) >= 1000, "The personalised subsample must contain at least 1000 samples"

subsample_fraction.to_csv('features_personalised.csv')

print(subsample_fraction.shape)
```

## Personalised Dataset

## Outlier Detection

### Cell 27

```python
outlier_summary = []

for feature in all_features:

    q1 = subsample_fraction[feature].quantile(0.25)
    q3 = subsample_fraction[feature].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outlier_count = ((subsample_fraction[feature] < lower_fence) | (subsample_fraction[feature] > upper_fence)).sum()

    outlier_summary.append({'feature': feature, 'lower_fence': lower_fence, 'upper_fence': upper_fence, 'outliers': outlier_count, 'outlier_pct': 100 * outlier_count / len(subsample_fraction)})

outlier_summary = pandas.DataFrame(outlier_summary).set_index('feature')

outlier_summary.round(2)
```

### Cell 28

```python
matplotlib.pyplot.figure(figsize = (10, 4))

matplotlib.pyplot.bar(outlier_summary.index, outlier_summary['outlier_pct'], color = 'salmon', edgecolor = 'black')

matplotlib.pyplot.title('Samples Outside the IQR Fences (Detected, Not Removed)')
matplotlib.pyplot.xlabel('Feature')
matplotlib.pyplot.ylabel('% of samples')
matplotlib.pyplot.xticks(rotation = 45)

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/outlier_detection.png', dpi = 150)

matplotlib.pyplot.show()
```

## Encoding and Scaling

### Cell 30

```python
key_encoded = subsample_fraction['key'].astype('category').cat.codes

mode_encoded = subsample_fraction['mode'].map({'major': 1, 'minor': 0})

encoded_categoricals = pandas.DataFrame({'key_encoded': key_encoded, 'mode_encoded': mode_encoded})

encoded_categoricals.head()
```

### Cell 31

```python
import sklearn.preprocessing

columns = subsample_fraction[all_features]

scaler = sklearn.preprocessing.StandardScaler(copy = True)

scaled = scaler.fit_transform(columns)

pandas.DataFrame(scaled, columns = all_features, index = subsample_fraction.index).describe().round(2)
```

## Unsupervised Learning: Bayesian Gaussian Mixture

### Cell 33

```python
import sklearn.mixture

bgmm = sklearn.mixture.BayesianGaussianMixture(n_components = 17, covariance_type = 'full', weight_concentration_prior = 0.1, max_iter = 180, random_state = 202300017)

bgmm.fit(scaled)

active_clusters = [i for i, weight in enumerate(bgmm.weights_) if weight > 0.01]

probabilities = bgmm.predict_proba(scaled)

subsample_fraction['cluster_numeric'] = [active_clusters[probabilities[i, active_clusters].argmax()] for i in range(len(scaled))]

print('Active clusters:', active_clusters)
print('Cluster sizes:')
print(subsample_fraction['cluster_numeric'].value_counts().sort_index())
```

### Cell 34

```python
medoid_label_mapping = {}

for cluster_id in active_clusters:

    cluster_mask = subsample_fraction['cluster_numeric'] == cluster_id

    if cluster_mask.any():

        best_match_position = probabilities[cluster_mask, cluster_id].argmax()

        medoid_label_mapping[cluster_id] = subsample_fraction[cluster_mask].index[best_match_position]

subsample_fraction['cluster_label'] = subsample_fraction['cluster_numeric'].map(medoid_label_mapping)

cluster_profile = subsample_fraction.groupby('cluster_numeric')[all_features].mean().round(3)

cluster_profile
```

## Supervised Learning: Random Forest and Logistic Regression

### Cell 36

```python
import sklearn.ensemble
import sklearn.linear_model

X = scaled
y = subsample_fraction['cluster_numeric'].values

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size = 0.2, random_state = 202300017, stratify = y)

rf = sklearn.ensemble.RandomForestClassifier(random_state = 202300017)
lr = sklearn.linear_model.LogisticRegression(max_iter = 1000, random_state = 202300017)

param_grid_rf = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None]
}

param_grid_lr = {
    'C': [0.1, 1, 10]
}

grid_search_rf = sklearn.model_selection.GridSearchCV(estimator = rf, param_grid = param_grid_rf, cv = 3, scoring = 'f1_macro', n_jobs = -1)
grid_search_lr = sklearn.model_selection.GridSearchCV(estimator = lr, param_grid = param_grid_lr, cv = 3, scoring = 'f1_macro', n_jobs = -1)

grid_search_rf.fit(X_train, y_train)
grid_search_lr.fit(X_train, y_train)

best_rf = grid_search_rf.best_estimator_
best_lr = grid_search_lr.best_estimator_

print('Best RF params:', grid_search_rf.best_params_)
print('Best LR params:', grid_search_lr.best_params_)
```

### Cell 37

```python
cv_strategy = sklearn.model_selection.StratifiedKFold(n_splits = 5, shuffle = True, random_state = 202300017)

cv_scores_rf = sklearn.model_selection.cross_val_score(best_rf, X_train, y_train, cv = cv_strategy, scoring = 'f1_macro', n_jobs = -1)
cv_scores_lr = sklearn.model_selection.cross_val_score(best_lr, X_train, y_train, cv = cv_strategy, scoring = 'f1_macro', n_jobs = -1)

print(f'RF CV F1-macro: {cv_scores_rf.mean():.4f} +/- {cv_scores_rf.std():.4f}')
print(f'LR CV F1-macro: {cv_scores_lr.mean():.4f} +/- {cv_scores_lr.std():.4f}')
```

### Cell 38

```python
import sklearn.metrics

best_rf.fit(X_train, y_train)
best_lr.fit(X_train, y_train)

y_pred_rf = best_rf.predict(X_test)
y_pred_lr = best_lr.predict(X_test)

labels = sorted(subsample_fraction['cluster_numeric'].unique())

for name, y_pred in (('RandomForest', y_pred_rf), ('LogisticRegression', y_pred_lr)):

    print(f'=== {name} ===')
    print(f'Accuracy: {sklearn.metrics.accuracy_score(y_test, y_pred):.4f}')
    print(f'F1 (macro): {sklearn.metrics.f1_score(y_test, y_pred, average = "macro", zero_division = 0):.4f}')
    print(sklearn.metrics.classification_report(y_test, y_pred, labels = labels, zero_division = 0))
```

### Cell 39

```python
import pathlib

pathlib.Path('figures').mkdir(exist_ok = True)

for name, y_pred in (('RandomForest', y_pred_rf), ('LogisticRegression', y_pred_lr)):

    matrix = sklearn.metrics.confusion_matrix(y_test, y_pred, labels = labels)

    matplotlib.pyplot.figure(figsize = (8, 6))
    matplotlib.pyplot.imshow(matrix, cmap = 'Blues')

    for i in range(len(labels)):
        for j in range(len(labels)):
            matplotlib.pyplot.text(j, i, matrix[i, j], ha = 'center', va = 'center', color = 'black', fontsize = 7)

    matplotlib.pyplot.title(f'Confusion Matrix - {name}')
    matplotlib.pyplot.xlabel('Predicted cluster')
    matplotlib.pyplot.ylabel('Actual cluster')
    matplotlib.pyplot.xticks(range(len(labels)), labels)
    matplotlib.pyplot.yticks(range(len(labels)), labels)
    matplotlib.pyplot.colorbar()
    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.savefig(f'figures/confusion_matrix_{name}.png', dpi = 150)
    matplotlib.pyplot.show()
```

### Cell 40

```python
matplotlib.pyplot.figure(figsize = (8, 5))

matplotlib.pyplot.boxplot([cv_scores_rf, cv_scores_lr], tick_labels = ['Random Forest', 'Logistic Regression'], patch_artist = True, boxprops = dict(facecolor = 'lightblue', color = 'black'), medianprops = dict(color = 'darkblue', linewidth = 1.5))

matplotlib.pyplot.title('5-Fold Cross-Validated F1-Macro by Model')
matplotlib.pyplot.ylabel('F1 (macro)')
matplotlib.pyplot.grid(axis = 'y', linestyle = '--', alpha = 0.5)

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/cv_comparison.png', dpi = 150)
matplotlib.pyplot.show()
```

### Cell 41

```python
feature_importances = pandas.Series(best_rf.feature_importances_, index = all_features).sort_values()

feature_importances.plot(kind = 'barh', figsize = (8, 5), color = 'skyblue', edgecolor = 'black')

matplotlib.pyplot.title('Random Forest Feature Importances')
matplotlib.pyplot.xlabel('Importance')

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/feature_importances.png', dpi = 150)
matplotlib.pyplot.show()
```

### Cell 42

```python
pathlib.Path('results').mkdir(exist_ok = True)

results = pandas.DataFrame([
    {'model': 'RandomForest', 'cv_f1_macro_mean': cv_scores_rf.mean(), 'cv_f1_macro_std': cv_scores_rf.std(), 'test_accuracy': sklearn.metrics.accuracy_score(y_test, y_pred_rf), 'test_f1_macro': sklearn.metrics.f1_score(y_test, y_pred_rf, average = 'macro', zero_division = 0)},
    {'model': 'LogisticRegression', 'cv_f1_macro_mean': cv_scores_lr.mean(), 'cv_f1_macro_std': cv_scores_lr.std(), 'test_accuracy': sklearn.metrics.accuracy_score(y_test, y_pred_lr), 'test_f1_macro': sklearn.metrics.f1_score(y_test, y_pred_lr, average = 'macro', zero_division = 0)}
])

results.to_csv('results/model_comparison.csv', index = False)

results.round(4)
```

### Cell 43

```python
subsample_fraction.to_csv('features_clustered.csv')

print('Saved features_clustered.csv')
```

### Cell 44

```python
pathlib.Path('results').mkdir(exist_ok = True)

cluster_profile.to_csv('results/cluster_profile.csv')

subsample_fraction['cluster_numeric'].value_counts().sort_index().to_csv('results/cluster_sizes.csv')

for name, y_pred in (('RandomForest', y_pred_rf), ('LogisticRegression', y_pred_lr)):

    with open(f'results/classification_report_{name}.txt', 'w') as report_file:
        report_file.write(sklearn.metrics.classification_report(y_test, y_pred, labels = labels, zero_division = 0))

pandas.DataFrame(grid_search_rf.cv_results_).to_csv('results/grid_search_rf.csv', index = False)
pandas.DataFrame(grid_search_lr.cv_results_).to_csv('results/grid_search_lr.csv', index = False)

print('Saved cluster profiles, classification reports and grid search results')
```

## AI Baseline (Appendix C)

### Cell 46

```python
import sklearn.cluster

ai_features = ['acousticness', 'danceability', 'energy', 'instrumentalness', 'liveness', 'loudness', 'mode', 'speechiness', 'tempo', 'valence']

ai_data = data.loc[subsample_fraction.index].copy()

ai_data['mode'] = ai_data['mode'].map({'major': 1, 'minor': 0})

key_numeric = ai_data['key'].map({label: value for value, label in pitch_class_map.items()})

ai_data['key_sin'] = numpy.sin(2 * numpy.pi * key_numeric / 12)
ai_data['key_cos'] = numpy.cos(2 * numpy.pi * key_numeric / 12)

ai_feature_columns = ai_features + ['key_sin', 'key_cos']

ai_scaled = sklearn.preprocessing.StandardScaler().fit_transform(ai_data[ai_feature_columns].astype(float))

print('AI feature matrix:', ai_scaled.shape)
```

### Cell 47

```python
k_scan = []

for k in range(2, 11):

    candidate = sklearn.cluster.KMeans(n_clusters = k, n_init = 10, random_state = 42)

    candidate_labels = candidate.fit_predict(ai_scaled)

    sizes = numpy.bincount(candidate_labels, minlength = k)

    k_scan.append({'k': k, 'silhouette': sklearn.metrics.silhouette_score(ai_scaled, candidate_labels), 'min_cluster_share': sizes.min() / sizes.sum(), 'inertia': candidate.inertia_})

k_scan = pandas.DataFrame(k_scan)

k_scan.round(4)
```

### Cell 48

```python
eligible = k_scan[k_scan['min_cluster_share'] >= 0.03]

ai_k = int(eligible.sort_values('silhouette', ascending = False).iloc[0]['k'])

stability_runs = []

for run in range(5):

    stability_model = sklearn.cluster.KMeans(n_clusters = ai_k, n_init = 10, random_state = 42 + run)

    stability_runs.append(stability_model.fit_predict(ai_scaled))

stability_scores = [sklearn.metrics.adjusted_rand_score(stability_runs[i], stability_runs[j]) for i in range(5) for j in range(i + 1, 5)]

ai_kmeans = sklearn.cluster.KMeans(n_clusters = ai_k, n_init = 50, random_state = 42)

ai_labels = ai_kmeans.fit_predict(ai_scaled)

ai_data['cluster'] = ai_labels

ai_profile = ai_data.groupby('cluster')[ai_features].mean().round(3)

print(f'AI chosen k = {ai_k}')
print(f'Mean pairwise ARI over 5 seeds = {numpy.mean(stability_scores):.3f} (min {numpy.min(stability_scores):.3f})')
print('Cluster sizes:', pandas.Series(ai_labels).value_counts().sort_index().to_dict())

ai_profile
```

## Comparing the Two Clustering Solutions

### Cell 50

```python
our_labels = subsample_fraction['cluster_numeric'].values

our_silhouette_own = sklearn.metrics.silhouette_score(scaled, our_labels)
ai_silhouette_own = sklearn.metrics.silhouette_score(ai_scaled, ai_labels)

our_silhouette_shared = sklearn.metrics.silhouette_score(ai_scaled, our_labels)
ai_silhouette_shared = sklearn.metrics.silhouette_score(scaled, ai_labels)

clustering_metrics = pandas.DataFrame([
    {'measure': 'Adjusted Rand Index (our 11 clusters vs AI 2 clusters)', 'value': sklearn.metrics.adjusted_rand_score(our_labels, ai_labels)},
    {'measure': 'Normalised Mutual Information', 'value': sklearn.metrics.normalized_mutual_info_score(our_labels, ai_labels)},
    {'measure': 'Our cluster count', 'value': len(numpy.unique(our_labels))},
    {'measure': 'AI cluster count', 'value': len(numpy.unique(ai_labels))},
    {'measure': 'Our silhouette, our 8-feature space', 'value': our_silhouette_own},
    {'measure': 'AI silhouette, its 12-feature space', 'value': ai_silhouette_own},
    {'measure': 'Our silhouette, AI 12-feature space', 'value': our_silhouette_shared},
    {'measure': 'AI silhouette, shared 8-feature space', 'value': ai_silhouette_shared}
])

clustering_metrics.round(4)
```

### Cell 51

```python
contingency_table = pandas.crosstab(pandas.Series(our_labels, name = 'our_cluster'), pandas.Series(ai_labels, name = 'ai_cluster'))

contingency_table['total'] = contingency_table.sum(axis = 1)

contingency_percent = contingency_table.drop(columns = 'total').div(contingency_table['total'], axis = 0).mul(100).round(1)

print('Counts per our cluster against the AI cluster:')
print(contingency_table)

print()
print('Row percentages:')
contingency_percent
```

### Cell 52

```python
clustering_metrics.to_csv('results/ai_clustering_comparison.csv', index = False)
contingency_table.to_csv('results/ai_cluster_contingency.csv')

print('Saved results/ai_clustering_comparison.csv and results/ai_cluster_contingency.csv')
```

### Cell 53

```python
import sklearn.decomposition

pca = sklearn.decomposition.PCA(n_components = 2)
pca_projection = pca.fit_transform(scaled)

figure, axes = matplotlib.pyplot.subplots(1, 2, figsize = (13, 5.5), sharex = True, sharey = True)

for axis, plot_labels, title in (
    (axes[0], our_labels, f'Our BGMM clusters ({len(numpy.unique(our_labels))})'),
    (axes[1], ai_labels, f'AI KMeans clusters ({len(numpy.unique(ai_labels))})')
):

    axis.scatter(pca_projection[:, 0], pca_projection[:, 1], c = plot_labels, cmap = 'tab20', s = 12, alpha = 0.8)
    axis.set_title(title)
    axis.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} of variance)')

axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} of variance)')

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/cluster_comparison_pca.png', dpi = 150)
matplotlib.pyplot.show()
```

## The two solutions overlap only weakly: ARI and NMI are both close to zero relative to the eleven clusters on offer, so the AI's KMeans split cuts across our archetypes rather than reproducing them. The contingency table shows why — its larger cluster absorbs most of our clusters, while a few of ours fall almost entirely into its smaller cluster.

## Supplementary: Classifier Comparison

### Cell 56

```python
import sklearn.pipeline

ai_estimators = {
    'LogisticRegression': (
        sklearn.pipeline.Pipeline([('scaler', sklearn.preprocessing.StandardScaler()), ('clf', sklearn.linear_model.LogisticRegression(max_iter = 5000, random_state = 42))]),
        {'clf__C': [0.01, 0.1, 1.0, 10.0, 100.0], 'clf__class_weight': [None, 'balanced']}
    ),
    'RandomForest': (
        sklearn.pipeline.Pipeline([('scaler', sklearn.preprocessing.StandardScaler()), ('clf', sklearn.ensemble.RandomForestClassifier(random_state = 42, n_jobs = 1))]),
        {'clf__n_estimators': [300, 600], 'clf__max_depth': [None, 16], 'clf__min_samples_leaf': [1, 3], 'clf__max_features': ['sqrt'], 'clf__class_weight': [None, 'balanced_subsample']}
    ),
    'HistGradientBoosting': (
        sklearn.pipeline.Pipeline([('scaler', sklearn.preprocessing.StandardScaler()), ('clf', sklearn.ensemble.HistGradientBoostingClassifier(random_state = 42))]),
        {'clf__learning_rate': [0.05, 0.1], 'clf__max_iter': [200, 400], 'clf__max_leaf_nodes': [15, 31], 'clf__l2_regularization': [0.0, 1.0]}
    )
}


def tune_and_score(estimators, X_train_data, X_test_data, y_train_data, y_test_data, seed):

    rows = []
    fitted = {}

    for name, (pipeline, grid) in estimators.items():

        inner_cv = sklearn.model_selection.StratifiedKFold(n_splits = 5, shuffle = True, random_state = seed)

        search = sklearn.model_selection.GridSearchCV(estimator = pipeline, param_grid = grid, scoring = 'f1_macro', cv = inner_cv, n_jobs = -1)

        search.fit(X_train_data, y_train_data)

        fitted[name] = search.best_estimator_

        predictions = search.best_estimator_.predict(X_test_data)

        rows.append({
            'model': name,
            'best_params': str(search.best_params_),
            'cv_f1_macro': search.best_score_,
            'accuracy': sklearn.metrics.accuracy_score(y_test_data, predictions),
            'balanced_accuracy': sklearn.metrics.balanced_accuracy_score(y_test_data, predictions),
            'f1_macro': sklearn.metrics.f1_score(y_test_data, predictions, average = 'macro', zero_division = 0),
            'f1_weighted': sklearn.metrics.f1_score(y_test_data, predictions, average = 'weighted', zero_division = 0),
            'cohen_kappa': sklearn.metrics.cohen_kappa_score(y_test_data, predictions)
        })

    return pandas.DataFrame(rows), fitted
```

### Cell 57

```python
ai_X_train, ai_X_test, ai_y_train, ai_y_test = sklearn.model_selection.train_test_split(ai_data[ai_feature_columns], ai_labels, test_size = 0.2, stratify = ai_labels, random_state = 42)

ai_end_to_end, ai_fitted = tune_and_score(ai_estimators, ai_X_train, ai_X_test, ai_y_train, ai_y_test, 42)

ai_end_to_end.drop(columns = ['best_params']).round(4)
```

### Cell 58

```python
ai_like_for_like, _ = tune_and_score(ai_estimators, X_train, X_test, y_train, y_test, 202300017)

ai_like_for_like.drop(columns = ['best_params']).round(4)
```

### Cell 59

```python
ours = pandas.DataFrame([
    {'pipeline': 'Ours (BGMM + 8 features)', 'model': 'RandomForest', 'cv_f1_macro': cv_scores_rf.mean(), 'test_accuracy': sklearn.metrics.accuracy_score(y_test, y_pred_rf), 'test_f1_macro': sklearn.metrics.f1_score(y_test, y_pred_rf, average = 'macro', zero_division = 0)},
    {'pipeline': 'Ours (BGMM + 8 features)', 'model': 'LogisticRegression', 'cv_f1_macro': cv_scores_lr.mean(), 'test_accuracy': sklearn.metrics.accuracy_score(y_test, y_pred_lr), 'test_f1_macro': sklearn.metrics.f1_score(y_test, y_pred_lr, average = 'macro', zero_division = 0)}
])

ai_same_target = ai_like_for_like[['model', 'cv_f1_macro', 'accuracy', 'f1_macro']].rename(columns = {'accuracy': 'test_accuracy', 'f1_macro': 'test_f1_macro'})
ai_same_target.insert(0, 'pipeline', 'AI models, our target and split')

ai_own = ai_end_to_end[['model', 'cv_f1_macro', 'accuracy', 'f1_macro']].rename(columns = {'accuracy': 'test_accuracy', 'f1_macro': 'test_f1_macro'})
ai_own.insert(0, 'pipeline', f'AI end-to-end (its own k={ai_k} labels)')

comparison = pandas.concat([ours, ai_same_target, ai_own], ignore_index = True)

comparison.to_csv('results/ai_baseline_comparison.csv', index = False)

comparison.round(4)
```

### Cell 60

```python
matplotlib.pyplot.figure(figsize = (11, 5))

positions = numpy.arange(len(comparison))

matplotlib.pyplot.bar(positions, comparison['test_f1_macro'], color = 'skyblue', edgecolor = 'black')

matplotlib.pyplot.axhline(sklearn.metrics.f1_score(y_test, y_pred_rf, average = 'macro', zero_division = 0), color = 'darkblue', linestyle = '--', label = 'Our Random Forest')

matplotlib.pyplot.xticks(positions, [f'{row.pipeline}\n{row.model}' for row in comparison.itertuples()], rotation = 20, ha = 'right', fontsize = 7)
matplotlib.pyplot.ylabel('Test F1 (macro)')
matplotlib.pyplot.title('Our models versus the AI baseline')
matplotlib.pyplot.legend()

matplotlib.pyplot.tight_layout()
matplotlib.pyplot.savefig('figures/ai_baseline_comparison.png', dpi = 150)
matplotlib.pyplot.show()
```

## Trained on our target and our split, the AI's wider hyper-parameter space does help: its Logistic Regression reaches a slightly higher test F1 than ours, and its Random Forest improves on our own. That is a fair concession, and the tuning section of the report should say so.

## Summary
