import polars as pl
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def scale_features(df: pl.DataFrame, cols):
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[cols].to_numpy())
    scaled_df = pl.DataFrame(scaled_values, schema=[f"{c}_scaled" for c in cols])
    return df.hstack(scaled_df)


def perform_kmeans(df: pl.DataFrame, features, n_clusters=7, random_state=42):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(df[features].to_numpy())
    return df.with_columns(pl.Series("Cluster", labels))


def evaluate_kmeans(df, features, k_range=range(2, 15)):
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(df[features].to_numpy())
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(df[features].to_numpy(), labels))
    return inertias, silhouettes
