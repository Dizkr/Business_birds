import polars as pl
import numpy as np
from datetime import datetime

def prepare_features_for_forecasting(
    df: pl.DataFrame,
    species_name: str,
    start_date: datetime = datetime(2020, 1, 1),
) -> pl.DataFrame:
    """
    Create all engineered features needed for forecasting species weekly counts.
    """

    # --- Clean & filter
    df = df.filter(pl.col("OBSERVATION DATE") >= pl.lit(start_date))

    # --- Weekly aggregation per species
    data_weeks = (
        df.sort("OBSERVATION DATE")
        .group_by_dynamic("OBSERVATION DATE", every="1w", group_by="COMMON NAME")
        .agg(pl.len().alias("counts"))
    )

    # --- Extract chosen species
    time_axis = data_weeks["OBSERVATION DATE"].unique().to_frame("OBSERVATION DATE")
    species_df = (
        data_weeks.filter(pl.col("COMMON NAME") == species_name)
        .drop("COMMON NAME")
        .join(time_axis, on="OBSERVATION DATE", how="right")
        .fill_null(0)
        .sort("OBSERVATION DATE")
    )

    # --- Rolling means/stds
    species_df = species_df.with_columns(
        [
            pl.col("counts").rolling_mean(window_size=w).alias(f"rolled_mean_{w}")
            for w in [2, 3, 4]
        ]
        + [
            pl.col("counts").rolling_std(window_size=w).alias(f"rolled_std_{w}")
            for w in [2, 3, 4]
        ]
    )

    # --- Shift by 52 weeks (yearly lag)
    features_to_shift = [
        "counts",
        "rolled_mean_2",
        "rolled_mean_3",
        "rolled_mean_4",
        "rolled_std_2",
        "rolled_std_3",
        "rolled_std_4",
    ]
    species_df = species_df.with_columns(
        [pl.col(f).shift(52).alias(f"{f}_shifted52") for f in features_to_shift]
    )

    # --- Drop unshifted rolling features
    species_df = species_df.drop(["rolled_mean_2", "rolled_mean_3", "rolled_mean_4",
                                  "rolled_std_2", "rolled_std_3", "rolled_std_4"])

    # --- Add time & trend features
    min_date = species_df["OBSERVATION DATE"].min()
    species_df = species_df.with_columns([
        (pl.col("OBSERVATION DATE").cast(pl.Date) - pl.lit(min_date))
        .dt.total_days()
        .alias("days_since_start"),
        pl.col("OBSERVATION DATE").dt.week().alias("week"),
    ])

    # separate step for squared term (can't reference new col in same call)
    species_df = species_df.with_columns(
        (pl.col("days_since_start") ** 2).alias("days_since_start^2")
    )

    # --- Add Fourier seasonal terms
    fourier_terms = []
    for k in range(1, 9):
        if k % 2 == 1:
            fourier_terms.append((np.sin((1 + k//2) * np.pi * pl.col("week") / 26)).alias(f"fourier{k}"))
        else:
            fourier_terms.append((np.cos((k//2) * np.pi * pl.col("week") / 26)).alias(f"fourier{k}"))

    species_df = species_df.with_columns(fourier_terms)

    return species_df.drop_nulls()



def compute_frequency(data: pl.DataFrame, min_count=1000) -> pl.DataFrame:
    freq = data["COMMON NAME"].value_counts()
    freq = freq.filter(pl.col("count") >= min_count)
    freq = freq.with_columns(
        (freq["count"] / data["SAMPLING EVENT IDENTIFIER"].n_unique()).alias("freq")
    )
    return freq

def categorize_frequency(freq_df: pl.DataFrame) -> pl.DataFrame:
    q1, q2 = freq_df.select([
        pl.col("freq").quantile(0.33).alias("q1"),
        pl.col("freq").quantile(0.66).alias("q2"),
    ]).row(0)
    return freq_df.with_columns(
        pl.when(pl.col("freq") <= q1).then(pl.lit("Rare"))
         .when(pl.col("freq") <= q2).then(pl.lit("Occasional"))
         .otherwise(pl.lit("Common"))
         .alias("Frequency Category")
    )

def compute_seasonality(filtered_data: pl.DataFrame) -> pl.DataFrame:
    months = pl.DataFrame({"OBSERVATION MONTH": list(range(1, 13))})
    species = filtered_data.select("COMMON NAME").unique()
    species_months = species.join(months, how="cross")

    sighting_by_month = (
        filtered_data.group_by(["COMMON NAME", "OBSERVATION MONTH"])
        .len()
        .rename({"len": "sightings"})
    )

    sighting_full = (
        species_months.join(sighting_by_month, on=["COMMON NAME", "OBSERVATION MONTH"], how="left")
        .fill_null(0)
    )

    seasonality = (
        sighting_full.group_by("COMMON NAME")
        .agg([
            pl.col("sightings").mean().alias("mean_monthly"),
            pl.col("sightings").std().alias("std_monthly"),
        ])
        .with_columns((pl.col("std_monthly") / pl.col("mean_monthly")).alias("cv_monthly"))
    )
    return seasonality

def categorize_seasonality(seasonality_df: pl.DataFrame) -> pl.DataFrame:
    q1, q2 = seasonality_df.select([
        pl.col("cv_monthly").quantile(0.33).alias("q1"),
        pl.col("cv_monthly").quantile(0.66).alias("q2"),
    ]).row(0)
    return seasonality_df.with_columns(
        pl.when(pl.col("cv_monthly") <= q1).then(pl.lit("Resident"))
         .when(pl.col("cv_monthly") <= q2).then(pl.lit("Partial migrant"))
         .otherwise(pl.lit("Strong migrant"))
         .alias("Seasonality Category")
    )

def compute_breadth(data: pl.DataFrame) -> pl.DataFrame:
    lat_min, lat_max = data["LATITUDE"].min(), data["LATITUDE"].max()
    lon_min, lon_max = data["LONGITUDE"].min(), data["LONGITUDE"].max()
    cell_h = (lat_max - lat_min) / 25
    cell_w = (lon_max - lon_min) / 25

    data = data.with_columns([
        ((pl.col("LATITUDE") - lat_min) / cell_h).floor().cast(pl.Int32).alias("lat_bin"),
        ((pl.col("LONGITUDE") - lon_min) / cell_w).floor().cast(pl.Int32).alias("lon_bin")
    ])

    filled_bins = data.select(["lon_bin", "lat_bin"]).unique().height

    breadth = data.group_by("COMMON NAME").agg(
        (pl.struct(["lon_bin", "lat_bin"]).n_unique() / filled_bins).alias("breadth")
    )

    return breadth

def categorize_breadth(breadth_df: pl.DataFrame) -> pl.DataFrame:
    q1, q2 = breadth_df.select([
        pl.col("breadth").quantile(0.33).alias("q1"),
        pl.col("breadth").quantile(0.66).alias("q2"),
    ]).row(0)
    return breadth_df.with_columns(
        pl.when(pl.col("breadth") <= q1).then(pl.lit("Narrow"))
         .when(pl.col("breadth") <= q2).then(pl.lit("Medium"))
         .otherwise(pl.lit("Broad"))
         .alias("Breadth Category")
    )

def compute_quantiles(df: pl.DataFrame, col: str, q=(0.33, 0.66)) -> tuple[float, float]:
    q1, q2 = df.select([
        pl.col(col).quantile(q[0]).alias("q1"),
        pl.col(col).quantile(q[1]).alias("q2")
    ]).row(0)
    return q1, q2

def prepare_temporal_features(df: pl.DataFrame) -> pl.DataFrame:
    
    
    # total species frequencies
    total_sightings = (
        df["COMMON NAME"].value_counts()
        .with_columns(
            (pl.col("count") / df["SAMPLING EVENT IDENTIFIER"].n_unique())
            .alias("total_frequency")
        )
        .rename({"count": "total_sightings"})
    )

    # weekly sightings
    weekly_sightings = (
        df.group_by(["COMMON NAME", "OBSERVATION YEAR", "OBSERVATION WEEK"])
        .len()
        .rename({"len": "weekly_sightings"})
    )

    # weekly checklist effort
    weekly_checklists = (
        df.group_by(["OBSERVATION YEAR", "OBSERVATION WEEK"])
        .agg(pl.col("SAMPLING EVENT IDENTIFIER").n_unique().alias("weekly_checklists"))
    )

    # merge all
    df_out = (
        weekly_sightings
        .join(weekly_checklists, on=["OBSERVATION YEAR", "OBSERVATION WEEK"], how="left")
        .join(total_sightings, on=["COMMON NAME"], how="left")
        .with_columns((pl.col("weekly_sightings") / pl.col("weekly_checklists"))
                      .alias("weekly_frequency"))
    )
    return df_out
