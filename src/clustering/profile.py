import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.sparse import issparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.data.loader import prepare_data
from src.preprocessing.pipelines import (
    build_clustering_preprocessor,
    prepare_clustering_frame,
)
from src.utils import load_config, out_dir


def main():
    config = load_config()
    seed = config["seed"]
    task = config["tasks"]["clustering"]
    task["numeric"] = [column for column in task["numeric"] if column != "ADR"]
    splits, _ = prepare_data(config)

    train = prepare_clustering_frame(splits["train"], config)
    validation = prepare_clustering_frame(splits["val"], config)
    prep = build_clustering_preprocessor(config)
    X_train = prep.fit_transform(train)
    X_val = prep.transform(validation)
    if issparse(X_train):
        X_train = X_train.toarray()
        X_val = X_val.toarray()

    model = KMeans(n_clusters=2, n_init=10, random_state=seed)
    train_labels = model.fit_predict(X_train)
    val_labels = model.predict(X_val)

    destination = out_dir("clustering")
    profiles, metrics = [], []
    categorical = task["categorical"]

    for name, frame, matrix, labels in [
        ("Train", train, X_train, train_labels),
        ("Validation", validation, X_val, val_labels),
    ]:
        groups = frame.assign(Cluster=labels).groupby("Cluster")
        profile = groups[task["numeric"]].mean()
        profile.insert(0, "Bookings", groups.size())
        profile.insert(1, "Share (%)", 100 * groups.size() / len(frame))
        for column in categorical:
            profile[f"Most common {column}"] = groups[column].agg(
                lambda values: next(iter(values.mode()), "Unknown")
            )
        profile.insert(0, "Split", name)
        profiles.append(profile.reset_index())

        valid = 2 <= len(groups) < len(frame)
        metrics.append({
            "Split": name,
            "Bookings": len(frame),
            "Observed clusters": len(groups),
            "Silhouette": (
                silhouette_score(
                    matrix, labels, sample_size=min(5000, len(frame)),
                    random_state=seed,
                )
                if valid else np.nan
            ),
            "Davies-Bouldin": (
                davies_bouldin_score(matrix, labels) if valid else np.nan
            ),
        })

    profiles = pd.concat(profiles, ignore_index=True)
    metrics = pd.DataFrame(metrics)
    profiles.to_csv(destination / "milestone2_kmeans_profiles.csv", index=False)
    metrics.to_csv(destination / "milestone2_kmeans_metrics.csv", index=False)

    # Fit PCA on training bookings and plot validation assignments.
    pca = PCA(n_components=2, random_state=seed).fit(X_train)
    projection = pca.transform(X_val)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster in np.unique(val_labels):
        points = projection[val_labels == cluster]
        ax.scatter(
            points[:, 0], points[:, 1], s=9, alpha=0.5,
            label=f"Cluster {cluster} ({len(points):,} bookings)",
        )
    ax.set(
        xlabel="PC1",
        ylabel="PC2",
        title="K-Means booking groups on validation",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination / "milestone2_kmeans_pca.png", dpi=160)
    plt.close(fig)

    # Use a fixed subset to keep the hierarchical plot readable.
    rng = np.random.default_rng(seed)
    subset = rng.choice(len(X_train), size=min(500, len(X_train)), replace=False)
    tree = linkage(X_train[subset], method="ward")
    fig, ax = plt.subplots(figsize=(9, 5))
    dendrogram(tree, truncate_mode="lastp", p=20, ax=ax)
    ax.set(
        xlabel="Leaf groups",
        ylabel="Ward linkage distance",
        title="Agglomerative dendrogram on 500 training bookings",
    )
    fig.tight_layout()
    fig.savefig(destination / "milestone2_ward_dendrogram.png", dpi=160)
    plt.close(fig)

    print("\nK-Means metrics")
    print(metrics.round(4).to_string(index=False))
    print("\nCluster profiles")
    print(profiles.round(3).to_string(index=False))
    print(f"\nSaved the two CSVs and two plots to {destination}")


if __name__ == "__main__":
    main()
  
