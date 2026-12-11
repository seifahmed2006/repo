import joblib
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.data.loader import prepare_data, task_view
from src.preprocessing.pipelines import build_supervised_preprocessor
from src.utils import ROOT, load_config, out_dir, task_features


def main():
    config = load_config()
    splits, _ = prepare_data(config)

    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    rows = []

    for task in ["regression", "classification"]:
        train = task_view(splits["train"], config, task)
        features = task_features(config, task)
        target = config["tasks"][task]["target"]

        prep = build_supervised_preprocessor(config, task)
        X = prep.fit_transform(train[features])

        pca = PCA(n_components=0.95, svd_solver="full")
        pca.fit(X)

        joblib.dump(
            {"preprocessor": prep, "transformer": pca},
            artifacts / f"{task}_pca.joblib"
        )

        rows.append({
            "Task": task,
            "Method": "PCA",
            "Original features": X.shape[1],
            "Retained components": pca.n_components_,
            "Explained variance": pca.explained_variance_ratio_.sum()
        })

        if task == "classification":
            lda = LinearDiscriminantAnalysis(n_components=1)
            lda.fit(X, train[target])

            joblib.dump(
                {"preprocessor": prep, "transformer": lda},
                artifacts / "classification_lda.joblib"
            )

            rows.append({
                "Task": task,
                "Method": "LDA",
                "Original features": X.shape[1],
                "Retained components": 1,
                "Explained variance": lda.explained_variance_ratio_.sum()
            })

    results = pd.DataFrame(rows)
    results.to_csv(out_dir() / "dimensionality_summary.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
