from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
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

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(random_state=seed, n_jobs=-1),
    }

    rows = []
    for name, model in models.items():
        pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(config, "classification")),
            ("model", model),
        ])

        print(f"Training {name}...", flush=True)
        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

        predictions = pipeline.predict(X_val)
        cancel_probabilities = pipeline.predict_proba(X_val)[:, 1]
        scores = classification_metrics(y_val, predictions, cancel_probabilities)
        rows.append({
            "Model": name,
            "Average precision": average_precision_score(y_val, cancel_probabilities),
            **scores,
            "Fit seconds": fit_seconds,
        })

    results = pd.DataFrame(rows).sort_values("Average precision", ascending=False)
    path = out_dir("classification") / "untuned_comparison.csv"
    results.to_csv(path, index=False)
    print("\nUntuned cancellation results on validation")
    print(results.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
