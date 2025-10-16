from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
import polars as pl
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import root_mean_squared_error

def train_test_split_by_last_year(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Split a Polars DataFrame into training and test sets based on the last 365 days.

    Assumes df contains a 'days_since_start' column counting days from the first observation.
    """
    max_day = df["days_since_start"].max()
    cutoff = max_day - 365

    train_df = df.filter(pl.col("days_since_start") < cutoff)
    test_df = df.filter(pl.col("days_since_start") >= cutoff)

    return train_df, test_df

def linear_forecast(train_df: pl.DataFrame, test_df: pl.DataFrame):
    """
    Linear regression forecast using days_since_start and its squared term to uncover trend.
    """
    model_linear = LinearRegression()
    X1_train = train_df.select(["days_since_start", "days_since_start^2"])
    X1_test = test_df.select(["days_since_start", "days_since_start^2"])
    y_train = train_df["counts"]

    model_linear.fit(X1_train, y_train)

    train_pred = model_linear.predict(X1_train)
    test_pred = model_linear.predict(X1_test)

    train_rmse = root_mean_squared_error(train_df["counts"], train_pred)
    test_rmse = root_mean_squared_error(test_df["counts"], test_pred)

    return train_pred, test_pred, train_rmse, test_rmse

def trend_scaled_forecast(train_df: pl.DataFrame, test_df: pl.DataFrame):
    """
    Baseline trend-scaled forecast using last year's shifted values and trend.
    
    Parameters
    ----------
    train_df : pl.DataFrame
        Training DataFrame with all necessary columns.
    test_df : pl.DataFrame
        Test DataFrame with all necessary columns.
    
    Returns
    -------
    train_pred : pl.Series
        Predictions on the training set.
    test_pred : pl.Series
        Predictions on the test set.
    test_rmse : float
        RMSE on the test set.
    """
    # --- Fit linear trend on train    
    model_linear = LinearRegression()
    X1_train = train_df.select(["days_since_start", "days_since_start^2"])
    y_train = train_df["counts"]
    
    model_linear.fit(X1_train, y_train)
    
    # --- Compute predicted trend for train and test
    full_df = pl.concat([train_df, test_df]).sort("OBSERVATION DATE")

    X1_full = full_df.select(["days_since_start", "days_since_start^2"])
    full_df = full_df.with_columns(
        pl.Series(model_linear.predict(X1_full)).alias("y_pred_linear")
    )

    full_df = full_df.with_columns(
        pl.col("y_pred_linear").shift(52).alias("y_pred_linear_rolled")
    )

    full_df = full_df.with_columns(
        (pl.col("counts_shifted52")*pl.col("y_pred_linear")/pl.col("y_pred_linear_rolled"))
        .alias("baseline_prediction")
    )
  
    # Get train predictions
    train_pred = full_df.filter(pl.col("OBSERVATION DATE").is_in(train_df["OBSERVATION DATE"]))["baseline_prediction"]

    # Get test predictions
    test_pred = full_df.filter(pl.col("OBSERVATION DATE").is_in(test_df["OBSERVATION DATE"]))["baseline_prediction"]
    
    # --- Compute RMSE
    test_rmse = root_mean_squared_error(test_df["counts"], test_pred)
    
    return train_pred, test_pred, test_rmse

def linear_seasonality_forecast(train_df: pl.DataFrame, test_df: pl.DataFrame):
    """
    Forecast capturing overall trend and seasonality with linear regression.
    
    Parameters
    ----------
    train_df : pl.DataFrame
        Training DataFrame with all necessary columns.
    test_df : pl.DataFrame
        Test DataFrame with all necessary columns.
    
    Returns
    -------
    train_pred : pl.Series
        Predictions on the training set.
    test_pred : pl.Series
        Predictions on the test set.
    test_rmse : float
        RMSE on the test set.
    """
    # --- Fit linear trend on train    
    model_linear = LinearRegression()
    X1_train = train_df.select(["days_since_start", "days_since_start^2"])
    X1_test = test_df.select(["days_since_start", "days_since_start^2"])
    y_train = train_df["counts"]
    
    model_linear.fit(X1_train, y_train)
  
    # Get train predictions
    train_linear = model_linear.predict(X1_train)

    # Get test predictions
    test_linear = model_linear.predict(X1_test)

    # --- Fit seasonal trend on train 
    model_seasonal = LinearRegression()
    X2_features = ["days_since_start", "fourier1", "fourier2", "fourier3", "fourier4", "fourier5", "fourier6", "fourier7", "fourier8"]
    X2_train = train_df.select(X2_features)
    X2_test = test_df.select(X2_features)
    y_seasonal_train = y_train / train_linear

    model_seasonal.fit(X2_train, y_seasonal_train)

    # Get train predictions
    train_seasonal = model_seasonal.predict(X2_train)

    # Get test predictions
    test_seasonal = model_seasonal.predict(X2_test)

    # Final predictions
    train_pred = train_seasonal * train_linear
    test_pred = test_seasonal * test_linear

    # --- Compute RMSE
    train_rmse = root_mean_squared_error(train_df["counts"], train_pred)
    test_rmse = root_mean_squared_error(test_df["counts"], test_pred)
    
    return train_pred, test_pred, train_rmse, test_rmse


def hybrid_forecast(train_df: pl.DataFrame, test_df: pl.DataFrame):
    """
    Hybrid forecast using linear trend + XGB residual correction.
    
    Parameters
    ----------
    train_df : pl.DataFrame
        Training DataFrame with all necessary columns.
    test_df : pl.DataFrame
        Test DataFrame with all necessary columns.
    X2_features : list
        List of feature column names to use for residual modeling.
    
    Returns
    -------
    train_pred : pl.Series
        Predictions on the training set.
    test_pred : pl.Series
        Predictions on the test set.
    test_rmse : float
        RMSE on the test set.
    """
    # --- Linear trend
    X1_train = train_df.select(["days_since_start", "days_since_start^2"])
    X1_test = test_df.select(["days_since_start", "days_since_start^2"])
    y_train = train_df["counts"]

    model_linear = LinearRegression()
    model_linear.fit(X1_train, y_train)

    # Linear trend for train and test
    linear_train = model_linear.predict(X1_train)
    linear_test = model_linear.predict(X1_test)

    # --- Residuals for XGB
    X2_train = train_df.drop(["counts", "OBSERVATION DATE"])
    X2_test = test_df.drop(["counts", "OBSERVATION DATE"])

    y_resid_train = y_train / linear_train

    model_xgb = XGBRegressor(max_depth = 4, gamma = 0.5, eta = 0.6)
    model_xgb.fit(X2_train, y_resid_train)

    # XGB residual predictions
    resid_train_pred = model_xgb.predict(X2_train)
    resid_test_pred = model_xgb.predict(X2_test)

    # --- Hybrid predictions
    train_pred = resid_train_pred * linear_train
    test_pred = resid_test_pred * linear_test

    # --- Compute RMSE
    train_rmse = root_mean_squared_error(train_df["counts"], train_pred)
    test_rmse = root_mean_squared_error(test_df["counts"], test_pred)

    return train_pred, test_pred, train_rmse, test_rmse
