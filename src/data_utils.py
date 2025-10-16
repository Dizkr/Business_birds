# src/data_utils.py
import polars as pl
from datetime import datetime

def load_data(data_path: str, sampling_path: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load raw eBird observation and sampling data."""
    data = pl.read_csv(data_path, separator="\t", quote_char=None)
    sampling = pl.read_csv(sampling_path, separator="\t", quote_char=None)

    # Convert date column
    data = data.with_columns(
        data["OBSERVATION DATE"].str.to_date(format="%Y-%m-%d").alias("OBSERVATION DATE")
    )
    sampling = sampling.with_columns(
        sampling["OBSERVATION DATE"].str.to_date(format="%Y-%m-%d").alias("OBSERVATION DATE")
    )

    return data, sampling


def preprocess_data(data: pl.DataFrame, start_date: str = "2020-01-01") -> pl.DataFrame:
    """Clean and preprocess the eBird dataset."""
    data = data.with_columns(
        data["OBSERVATION DATE"].dt.year().alias("OBSERVATION YEAR")
    )
    data = data.with_columns(
        data["OBSERVATION DATE"].dt.month().alias("OBSERVATION MONTH")
    )
    data = data.with_columns(
        data["OBSERVATION DATE"].dt.week().alias("OBSERVATION WEEK")
    )

    # Filter by date
    data = data.filter(pl.col("OBSERVATION DATE") >= pl.lit(datetime.fromisoformat(start_date)))

    return data

def preprocess_sampling(sampling: pl.DataFrame, start_date: str = "2020-01-01") -> pl.DataFrame:
    """Clean and preprocess the eBird sampling data."""
    sampling = sampling.with_columns(
        sampling["OBSERVATION DATE"].dt.year().alias("OBSERVATION YEAR")
    )
    sampling = sampling.with_columns(
        sampling["OBSERVATION DATE"].dt.month().alias("OBSERVATION MONTH")
    )
    sampling = sampling.with_columns(
        sampling["OBSERVATION DATE"].dt.week().alias("OBSERVATION WEEK")
    )

    # Filter by date
    sampling = sampling.filter(pl.col("OBSERVATION DATE") >= pl.lit(datetime.fromisoformat(start_date)))

    sampling = sampling.sort("OBSERVATION DATE").group_by_dynamic("OBSERVATION DATE", every="1w").agg(pl.col("SAMPLING EVENT IDENTIFIER").n_unique().alias("unique_checklists"))

    return sampling


def save_processed(data: pl.DataFrame, sampling: pl.DataFrame, out_data_path: str, out_sampling_path: str):
    """Save processed data to TSV files."""
    data.write_csv(out_data_path, separator="\t")
    sampling.write_csv(out_sampling_path, separator="\t")
    print(f"Processed files saved to:\n{out_data_path}\n{out_sampling_path}")

def load_features(path: str) -> pl.DataFrame:
    return pl.read_parquet(path)
