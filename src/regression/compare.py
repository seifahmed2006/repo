from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data.loader import prepare_data, task_view
from src.evaluation.metrics import regression_metrics
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.utils import load_config, task_features


def main():
    config = load_config()
    splits, _ = prepare_data(config)

    train = task_view(splits["train"], config, "regression")
    validation = task_view(splits["val"], config, "regression")

    features = task_features(config, "regression")
    target = config["tasks"]["regression"]["target"]
    seed = config["seed"]

    models = {
        "Ridge": Ridge(solver="lsqr"),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
    }

    rows = []
    for name, model in models.items():
        pipeline = Pipeline([
            ("prep", build_supervised_preprocessor(config, "regression")),
            ("model", model),
        ])

        print(f"Training {name}...", flush=True)
        start = perf_counter()
        pipeline.fit(train[features], train[target])
        fit_seconds = perf_counter() - start

        predictions = pipeline.predict(validation[features])
        rows.append({
            "Model": name,
            **regression_metrics(validation[target], predictions),
            "Fit seconds": fit_seconds,
        })

    results = pd.DataFrame(rows).sort_values("MAE")
    from src.utils import out_dir
    destination = out_dir("regression") / "untuned_comparison.csv"
    results.to_csv(destination, index=False)
    print(f"Saved to {destination}")
    print("\nUntuned ADR regression results on validation")
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
