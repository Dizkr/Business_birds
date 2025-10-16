import polars as pl

def compute_anomaly_flags(df: pl.DataFrame) -> pl.DataFrame:
    # historical baselines
    stats = (
        df.group_by(["COMMON NAME", "OBSERVATION WEEK"])
        .agg([
            pl.mean("weekly_frequency").alias("historical_mean_frequency"),
            pl.std("weekly_frequency").alias("historical_std_frequency")
        ])
        .fill_null(strategy="zero")
    )

    df = df.join(stats, on=["COMMON NAME", "OBSERVATION WEEK"], how="left")

    epsilon = 1e-6
    df = df.with_columns([
        ((pl.col("weekly_frequency") - pl.col("historical_mean_frequency")) 
         / (pl.col("historical_std_frequency") + epsilon)).alias("zscore_deviation"),
        (pl.col("weekly_frequency") / (pl.col("historical_mean_frequency") + epsilon))
        .alias("ratio_deviation"),
        (pl.col("total_sightings") < 50).alias("rare_flag"),
        (pl.col("zscore_deviation").abs() > 1.75).alias("temporal_flag_zscore"),
        ((pl.col("ratio_deviation") > 4) | (pl.col("ratio_deviation") < 0.25))
        .alias("temporal_flag_ratio")
    ])
    return df
