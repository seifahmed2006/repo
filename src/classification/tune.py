import json
from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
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

    X_train, y_train = train[features], train[target]
    X_val, y_val = validation[features], validation[target]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    experiments = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=seed),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=seed),
            {
                "model__max_depth": [None, 8, 16],
                "model__min_samples_leaf": [1, 5, 15],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {
                "model__max_depth": [None, 16],
                "model__min_samples_leaf": [1, 5],
            },
        ),
    ]

    results_dir = out_dir("classification")
    untuned = pd.read_csv(
        results_dir / "untuned_comparison.csv"
    ).set_index("Model")

    rows = []
    for name, model, grid in experiments:
        print(f"\nTuning {name}...", flush=True)
        pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(config, "classification")),
            ("model", model),
        ])
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="average_precision",
            cv=folds,
            verbose=1,
            error_score="raise",
        )

        start = perf_counter()
        search.fit(X_train, y_train)
        search_seconds = perf_counter() - start

        predictions = search.predict(X_val)
        probabilities = search.predict_proba(X_val)[:, 1]
        tuned_ap = average_precision_score(y_val, probabilities)
        untuned_ap = untuned.loc[name, "Average precision"]
        best_settings = {
            key.removeprefix("model__"): value
            for key, value in search.best_params_.items()
        }

        rows.append({
            "Model": name,
            "CV average precision": search.best_score_,
            "Untuned validation AP": untuned_ap,
            "Tuned validation AP": tuned_ap,
            "Change in validation AP": tuned_ap - untuned_ap,
            **classification_metrics(y_val, predictions, probabilities),
            "Search seconds": search_seconds,
            "Best settings": json.dumps(best_settings),
        })

    results = pd.DataFrame(rows).sort_values("Tuned validation AP", ascending=False)
    path = results_dir / "tuned_results.csv"
    results.to_csv(path, index=False)
    print("\nCancellation classification tuning results")
    print(results.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
