# Birds Mean Business: Segmentation, Forecasting and Anomaly Detection with eBird Data

This portfolio project explores **real-world data analysis and forecasting techniques** through the lens of bird ecology — treating bird species like business “customers” and their sightings as “transactions.”\
Using the **eBird** citizen-science dataset from Poland (2020–present), each subproject applies **data science methods** (segmentation, forecasting, anomaly detection) that mirror common **business analytics problems** such as customer segmentation, demand forecasting, and anomaly detection.

The goal is to demonstrate **end-to-end analytical thinking** — from data cleaning and feature engineering to model interpretation — while drawing parallels between ecological and business intelligence workflows.

------------------------------------------------------------------------

## Project Structure

| Notebook | Focus | Business Analogy |
|---------------------|-------------------|--------------------------------|
| `01_segmentation` | Segmenting species by frequency, seasonality, and geographic breadth using quantile rules and K-Means clustering. | Customer segmentation (loyalty, predictability, market reach). |
| `02_forecasting` | Forecasting Great Tit weekly observations using trend, seasonal, and hybrid XGBoost models. | Demand forecasting and model evolution (from naive to ML hybrid). |
| `03_anomaly_detection` | Detecting temporal anomalies in species frequency normalized by observation effort. | Performance monitoring and anomaly detection after accounting for seasonality. |

The preprocessing and shared utilities (`00_preprocessing`, `src/`) handle data loading, cleaning, and visualization.

------------------------------------------------------------------------

## How to Run

1.  Clone this repository and install dependencies:

    `bash pip install -r requirements.txt`

2.  Place eBird data exports in the data/raw/ folder and run preprocessing:

3.  Execute individual notebooks (`01_`, `02_`, `03_`) in sequence or independently — each is self-contained.

## Key Takeaway

This project bridges ecological analysis and business analytics, showing how concepts like seasonality, trend decomposition, and anomaly detection apply across domains. From clustering bird populations to forecasting species activity, it demonstrates how data-driven reasoning transforms raw observations into interpretable insights.

## Tech Stack

Python — core language

Polars — fast data manipulation

Matplotlib — visualization

Scikit-learn / XGBoost — modeling

NumPy / SciPy — numerical utilities

Jupyter / Markdown — analysis documentation

## Data Source

eBird Basic Dataset — Version: *EBD_relMar-2025*. Cornell Lab of Ornithology, Ithaca, New York. March 2025. https://ebird.org/data/download

## Data Access
This project uses the eBird Basic Dataset (EBD), which is available to registered users from the [eBird website](https://ebird.org/data/download) upon request.  
To reproduce the analysis:
1. Log in to eBird and request access to the EBD.
2. Download the dataset for your region.
3. Place the `.txt` files in the `data/raw/` folder before running the scripts.
