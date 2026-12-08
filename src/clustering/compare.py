from copy import deepcopy
from time import perf_counter

import pandas as pd
from scipy.sparse import issparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.data.loader import prepare_data
from src.preprocessing.pipelines import (
    build_clustering_preprocessor,
    prepare_clustering_frame,
)
from src.utils import load_config, out_dir


def main():
    config = deepcopy(load_config())
    splits, _ = prepare_data(config)
    seed = config["seed"]
    clustering = config["tasks"]["clustering"]
    clustering["numeric"] = [
        column for column in clustering["numeric"] if column != "ADR"
    ]

    train = splits["train"]
    sample = train.sample(n=min(5000, len(train)), random_state=seed)
    frame = prepare_clustering_frame(sample, config)
    prep = build_clustering_preprocessor(config)
    processed = prep.fit_transform(frame)
    X = processed.toarray() if issparse(processed) else processed

    algorithms = {
        "K-Means": lambda k: KMeans(n_clusters=k, n_init=10, random_state=seed),
        "Agglomerative": lambda k: AgglomerativeClustering(
            n_clusters=k, linkage="ward"
        ),
        "Gaussian Mixture": lambda k: GaussianMixture(
            n_components=k, covariance_type="diag", n_init=3, random_state=seed
        ),
    }

    rows = []
    for name, build_model in algorithms.items():
        for k in range(2, 11):
            print(f"Fitting {name}, k={k}...", flush=True)
            start = perf_counter()
            labels = build_model(k).fit_predict(X)
            fit_seconds = perf_counter() - start

            counts = pd.Series(labels).value_counts()
            valid = 2 <= len(counts) < len(X)
            rows.append({
                "Algorithm": name,
                "Requested clusters": k,
                "Observed clusters": len(counts),
                "Smallest cluster": int(counts.min()),
                "Silhouette": silhouette_score(X, labels) if valid else float("nan"),
                "Davies-Bouldin": (
                    davies_bouldin_score(X, labels) if valid else float("nan")
                ),
                "Fit seconds": fit_seconds,
            })

    results = pd.DataFrame(rows)
    baseline = results.loc[results["Requested clusters"].eq(8)]
    best = (
        results.dropna(subset=["Silhouette"])
        .sort_values(["Silhouette", "Davies-Bouldin"], ascending=[False, True])
        .drop_duplicates("Algorithm")
    )
    path = out_dir("clustering") / "milestone2_comparison.csv"
    results.to_csv(path, index=False)

    print(f"\nCompared on {len(sample)} training bookings.")
    print("\nCommon baseline (k=8)")
    print(baseline.round(4).to_string(index=False))
    print("\nBest result per algorithm by silhouette")
    print(best.round(4).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
