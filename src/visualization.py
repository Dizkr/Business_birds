import matplotlib.pyplot as plt
import seaborn as sns
import polars as pl

def plot_forecasts_combined(train_df, train_pred, test_df, test_pred, title="Forecast vs Actual"):
    plt.figure(figsize=(12, 5))
    
    # Scatter actuals
    plt.scatter(train_df["OBSERVATION DATE"], train_df["counts"], color='blue', label="Train Actual", alpha=0.6)
    plt.scatter(test_df["OBSERVATION DATE"], test_df["counts"], color='orange', label="Test Actual", alpha=0.6)
    
    # Line forecast
    plt.plot(train_df["OBSERVATION DATE"], train_pred, color='blue', linestyle='-', lw=2, label="Train Forecast")
    plt.plot(test_df["OBSERVATION DATE"], test_pred, color='orange', linestyle='-', lw=2, label="Test Forecast")
    
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Counts")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_time_series(series_df, title="Great Tit Weekly Observations Counts"):
    plt.figure(figsize=(12, 5))
    
    plt.scatter(series_df["OBSERVATION DATE"], series_df["counts"], color='blue')
    
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Counts")
    plt.tight_layout()
    plt.show()

def plot_comparison(series_df, observations_df, title="Great Tit and Total Weekly Observations Counts"):
    plt.figure(figsize=(12, 5))
    
    observations_df = observations_df.filter(pl.col("OBSERVATION DATE") >= series_df["OBSERVATION DATE"].min())

    plt.scatter(series_df["OBSERVATION DATE"], series_df["counts"], color='blue', label="Great Tit")
    plt.scatter(observations_df["OBSERVATION DATE"], observations_df["unique_checklists"], color='orange', label="Total")
    
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Counts")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_normalized(series_df, observations_df, title="Great Tit Weekly Observations Counts Normalized"):
    plt.figure(figsize=(12, 5))

    observations_df = observations_df.filter(pl.col("OBSERVATION DATE") >= series_df["OBSERVATION DATE"].min())

    plt.scatter(series_df["OBSERVATION DATE"], series_df["counts"]/observations_df["unique_checklists"], color='blue')
    
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Counts")
    plt.tight_layout()
    plt.show()


def plot_species_timeline(species_name: str, df: pl.DataFrame):
    """
    df: grouped_sighting_week DataFrame (Polars)
    species_name: str (COMMON NAME to plot)
    """
    # Filter for species
    df_sp = df.filter(pl.col("COMMON NAME") == species_name)

    # Compute historical mean + std per week (Polars only)
    weekly_stats = (
        df_sp.group_by("OBSERVATION WEEK")
        .agg([
            pl.mean("weekly_frequency").alias("historical_mean_frequency"),
            pl.std("weekly_frequency").alias("historical_std_frequency")
        ])
        .with_columns([
            (pl.col("historical_mean_frequency") + 1.75 * pl.col("historical_std_frequency")).alias("upper"),
            (pl.col("historical_mean_frequency") - 1.75 * pl.col("historical_std_frequency")).alias("lower"),
        ])
        .sort("OBSERVATION WEEK")
    )

    # Plot
    plt.figure(figsize=(12, 6))

    # Mean ± std band
    plt.fill_between(
        weekly_stats["OBSERVATION WEEK"],
        weekly_stats["lower"],
        weekly_stats["upper"],
        alpha=0.2, label="±1.75 std"
    )
    plt.plot(
        weekly_stats["OBSERVATION WEEK"],
        weekly_stats["historical_mean_frequency"],
        color="black", lw=2, label="Historical mean"
    )

    # Actual yearly values (colored by year)
    sns.scatterplot(
        x=df_sp["OBSERVATION WEEK"],
        y=df_sp["weekly_frequency"],
        hue=df_sp["OBSERVATION YEAR"],
        alpha=0.7,
        s=50,
        edgecolor="k",
        palette="tab10"
    )

    # Highlight anomalies
    anomalies = df_sp.filter(
        pl.col("temporal_flag_zscore") | pl.col("temporal_flag_ratio")
    )
    plt.scatter(
        anomalies["OBSERVATION WEEK"].to_numpy(),
        anomalies["weekly_frequency"].to_numpy(),
        color="red", marker="x", s=80, label="Anomalies"
    )

    plt.title(f"Weekly frequency of {species_name} with anomalies")
    plt.xlabel("Week of Year")
    plt.ylabel("Frequency (sightings / checklists)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def anomaly_summary_table(df, top_n=10):
    """
    Summarize anomalies per species.
    
    Parameters
    ----------
    df : polars.DataFrame
        Must contain columns:
        COMMON NAME, rare_flag, temporal_flag_zscore, temporal_flag_ratio
    top_n : int
        Number of top species to return
    """
    summary = (
        df.group_by("COMMON NAME")
        .agg([
            pl.col("temporal_flag_zscore").sum().alias("zscore_anomalies"),
            pl.col("temporal_flag_ratio").sum().alias("ratio_anomalies"),
            (pl.col("temporal_flag_zscore")/pl.col("total_sightings")).sum().alias("zscore_anomalies_percent"),
            (pl.col("temporal_flag_ratio")/pl.col("total_sightings")).sum().alias("ratio_anomalies_percent"),
        ])
        .with_columns(
            (pl.col("zscore_anomalies") 
             + pl.col("ratio_anomalies")).alias("total_anomalies"),
             ((pl.col("zscore_anomalies_percent") 
             + pl.col("ratio_anomalies_percent"))*100).round(2).alias("total_anomalies_percent")
        )
        .drop(["zscore_anomalies_percent", "ratio_anomalies_percent"])
        .sort("total_anomalies", descending=True)
        .head(top_n)
    )

    return summary
