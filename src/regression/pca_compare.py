import json

import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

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

    prep = build_supervised_preprocessor(config, "regression")
    X_train = prep.fit_transform(train[features])
    X_val = prep.transform(validation[features])
    if issparse(X_train):
        X_train = X_train.toarray()
        X_val = X_val.toarray()

    pca = PCA(n_components=0.95, svd_solver="full")
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    retained_variance = pca.explained_variance_ratio_.sum()

    print(
        f"PCA kept {pca.n_components_} of {X_train.shape[1]} features "
        f"and retained {retained_variance:.2%} of training variance.",
        flush=True,
    )

    results_dir = out_dir("regression")
    tuning = pd.read_csv(results_dir / "tuned_results.csv").set_index("Model")
    models = {
        "Ridge": Ridge(solver="lsqr"),
        "Random Forest": RandomForestRegressor(
            random_state=config["seed"], n_jobs=-1
        ),
    }

    rows = []
    for name, model in models.items():
        settings = json.loads(tuning.loc[name, "Best settings"])
        for representation, training, evaluation, variance in [
            ("Without PCA", X_train, X_val, 1.0),
            ("With PCA", X_train_pca, X_val_pca, retained_variance),
        ]:
            print(f"Fitting {name} ({representation})...", flush=True)
            fitted = clone(model).set_params(**settings)
            fitted.fit(training, train[target])
            rows.append({
                "Model": name,
                "Representation": representation,
                "Features": training.shape[1],
                "Training variance retained": variance,
                **regression_metrics(validation[target], fitted.predict(evaluation)),
            })

    results = pd.DataFrame(rows)
    path = results_dir / "pca_comparison.csv"
    results.to_csv(path, index=False)
    print(results.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
