import json
from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data.loader import prepare_data, task_view
from src.evaluation.metrics import regression_metrics
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.utils import load_config, out_dir, task_features


def main():
    config = load_config()
    splits, _ = prepare_data(config)
    train = task_view(splits["train"], config, "regression")
    validation = task_view(splits["val"], config, "regression")

    features = task_features(config, "regression")
    target = config["tasks"]["regression"]["target"]
    seed = config["seed"]

    X_train, y_train = train[features], train[target]
    X_val, y_val = validation[features], validation[target]
    folds = KFold(n_splits=3, shuffle=True, random_state=seed)

    experiments = [
        (
            "Ridge",
            Ridge(solver="lsqr"),
            {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        (
            "Decision Tree",
            DecisionTreeRegressor(random_state=seed),
            {
                "model__max_depth": [None, 12, 20],
                "model__min_samples_leaf": [1, 3, 8],
            },
        ),
        (
            "Random Forest",
            RandomForestRegressor(random_state=seed, n_jobs=-1),
            {
                "model__max_depth": [None, 20],
                "model__min_samples_leaf": [1, 3],
            },
        ),
    ]

    rows = []
    for name, model, grid in experiments:
        print(f"\nTuning {name}...", flush=True)
        pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(config, "regression")),
            ("model", model),
        ])
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="neg_mean_absolute_error",
            cv=folds,
            verbose=1,
            error_score="raise",
        )

        start = perf_counter()
        search.fit(X_train, y_train)
        search_seconds = perf_counter() - start
        predictions = search.predict(X_val)

        best_settings = {
            key.removeprefix("model__"): value
            for key, value in search.best_params_.items()
        }
        rows.append({
            "Model": name,
            "CV MAE": -search.best_score_,
            **regression_metrics(y_val, predictions),
            "Search seconds": search_seconds,
            "Best settings": json.dumps(best_settings),
        })

    results = pd.DataFrame(rows).sort_values("MAE")
    path = out_dir("regression") / "tuned_results.csv"
    results.to_csv(path, index=False)
    print("\nTuned ADR regression results on validation")
    print(results.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
