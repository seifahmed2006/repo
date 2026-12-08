import json

import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from src.data.loader import prepare_data
from src.evaluation.metrics import classification_metrics
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.utils import load_config, out_dir, task_features


def main():
    config = load_config()
    splits, _ = prepare_data(config)
    train, validation = splits["train"], splits["val"]
    features = task_features(config, "classification")
    target = config["tasks"]["classification"]["target"]
    seed = config["seed"]

    y_train, y_val = train[target], validation[target]
    prep = build_supervised_preprocessor(config, "classification")
    X_train = prep.fit_transform(train[features])
    X_val = prep.transform(validation[features])

    train_dense = X_train.toarray() if issparse(X_train) else X_train
    val_dense = X_val.toarray() if issparse(X_val) else X_val

    pca = PCA(n_components=0.95, svd_solver="full")
    train_pca = pca.fit_transform(train_dense)
    val_pca = pca.transform(val_dense)

    lda = LinearDiscriminantAnalysis(n_components=1)
    train_lda = lda.fit_transform(train_dense, y_train)
    val_lda = lda.transform(val_dense)

    print(
        f"PCA kept {train_pca.shape[1]} of {X_train.shape[1]} features "
        f"and retained {pca.explained_variance_ratio_.sum():.2%} "
        "of training variance.",
        flush=True,
    )

    representations = [
        ("Original", X_train, X_val),
        ("PCA", train_pca, val_pca),
        ("LDA", train_lda, val_lda),
    ]
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed, n_jobs=-1),
    }

    results_dir = out_dir("classification")
    tuned = pd.read_csv(results_dir / "tuned_results.csv").set_index("Model")
    rows = []

    for name, model in models.items():
        settings = json.loads(tuned.loc[name, "Best settings"])
        for representation, training, evaluation in representations:
            print(f"Fitting {name} with {representation} features...", flush=True)
            fitted = clone(model).set_params(**settings)
            fitted.fit(training, y_train)
            predictions = fitted.predict(evaluation)
            probabilities = fitted.predict_proba(evaluation)[:, 1]

            rows.append({
                "Model": name,
                "Representation": representation,
                "Features": training.shape[1],
                "Average precision": average_precision_score(y_val, probabilities),
                **classification_metrics(y_val, predictions, probabilities),
            })

    results = pd.DataFrame(rows).sort_values("Average precision", ascending=False)
    path = results_dir / "pca_lda_comparison.csv"
    results.to_csv(path, index=False)
    print("\nCancellation validation results")
    print(results.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
