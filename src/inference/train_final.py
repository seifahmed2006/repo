import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from src.data.loader import prepare_data, task_view
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.utils import ROOT, load_config, out_dir, task_features


def main():
    config = load_config()
    splits, _ = prepare_data(config)
    development = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    seed = config["seed"]

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    models = {
        "regression": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "classification": RandomForestClassifier(random_state=seed, n_jobs=-1),
    }

    for task, model in models.items():
        print(f"\nRefitting final {task} model on training + validation...", flush=True)
        destination = out_dir(task)
        tuning = pd.read_csv(destination / "tuned_results.csv").set_index("Model")
        settings = json.loads(tuning.loc["Random Forest", "Best settings"])

        train = task_view(development, config, task)
        test = task_view(splits["test"], config, task)
        features = task_features(config, task)
        target = config["tasks"][task]["target"]
        X_test, y_test = test[features], test[target]

        pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(config, task)),
            ("model", model.set_params(**settings)),
        ])

        start = perf_counter()
        pipeline.fit(train[features], train[target])
        fit_seconds = perf_counter() - start

        artifact_path = artifacts / f"{task}_pipeline.joblib"
        joblib.dump(pipeline, artifact_path, compress=3)
        loaded = joblib.load(artifact_path)

        np.testing.assert_allclose(
            pipeline.predict(X_test.iloc[:5]),
            loaded.predict(X_test.iloc[:5]),
        )

        predictions = loaded.predict(X_test)
        if task == "classification":
            positive_index = list(loaded.classes_).index(1)
            probabilities = loaded.predict_proba(X_test)[:, positive_index]
            np.testing.assert_allclose(
                pipeline.predict_proba(X_test.iloc[:5]),
                loaded.predict_proba(X_test.iloc[:5]),
            )
            scores = classification_metrics(y_test, predictions, probabilities)
            matrix = pd.DataFrame(
                confusion_matrix(y_test, predictions, labels=[0, 1]),
                index=["Actual kept", "Actual canceled"],
                columns=["Predicted kept", "Predicted canceled"],
            )
            matrix.to_csv(destination / "final_test_confusion_matrix.csv")
            print(matrix.to_string())
        else:
            scores = regression_metrics(y_test, predictions)

        results = pd.DataFrame([{
            "Model": "Random Forest",
            "Fit rows": len(train),
            "Test rows": len(test),
            **scores,
            "Fit seconds": fit_seconds,
            "Settings": json.dumps(settings),
        }])
        results.to_csv(destination / "final_test_results.csv", index=False)
        print(results.round(4).to_string(index=False))
        print(f"Saved and verified reload of {artifact_path}")


if __name__ == "__main__":
    main()
