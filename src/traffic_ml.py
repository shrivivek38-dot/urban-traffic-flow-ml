import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE
    / "data"
    / "raw"
    / "D:/Urban_Traffic_Flow_ML/data/raw/Metro_Interstate_Traffic_Volume.csv"
)

RESULTS = BASE / "results"

FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\n============================================")
print("URBAN TRAFFIC FLOW ML PROJECT")
print("TIME-ALIGNED VERSION")
print("============================================")

print("\nLoading:")
print(DATA_FILE)

df = pd.read_csv(DATA_FILE)

print("\nOriginal shape:")
print(df.shape)


# ============================================================
# DATETIME
# ============================================================

df["date_time"] = pd.to_datetime(
    df["date_time"],
    errors="coerce"
)

df = df.dropna(
    subset=["date_time"]
)


# ============================================================
# REMOVE DUPLICATE TIMESTAMPS
# ============================================================

duplicate_count = (
    df["date_time"].duplicated().sum()
)

print("\nDuplicate timestamp rows:")
print(duplicate_count)

df = (
    df
    .sort_values("date_time")
    .drop_duplicates(
        subset=["date_time"],
        keep="first"
    )
    .reset_index(drop=True)
)

print("\nShape after timestamp deduplication:")
print(df.shape)

print("\nUnique timestamps:")
print(df["date_time"].nunique())


# ============================================================
# CHECK TIMESTAMP GAPS
# ============================================================

time_diff = df["date_time"].diff()

hourly_intervals = (
    time_diff == pd.Timedelta(hours=1)
).sum()

non_hourly_intervals = (
    (time_diff != pd.Timedelta(hours=1))
    & time_diff.notna()
).sum()

print("\nTimestamp continuity after deduplication:")
print(
    "1-hour intervals:",
    hourly_intervals
)

print(
    "Non-hourly intervals:",
    non_hourly_intervals
)


# ============================================================
# CREATE TIME INDEX
# ============================================================

# Keep the timestamp as the index temporarily.
# This allows TRUE time-based lag matching.

df = (
    df
    .set_index("date_time")
    .sort_index()
)


# ============================================================
# TRUE TIME-ALIGNED LAG FEATURES
# ============================================================

print("\nCreating time-aligned lag features...")

df["traffic_lag_1h"] = (
    df["traffic_volume"]
    .reindex(
        df.index - pd.Timedelta(hours=1)
    )
    .values
)

df["traffic_lag_24h"] = (
    df["traffic_volume"]
    .reindex(
        df.index - pd.Timedelta(hours=24)
    )
    .values
)

df["traffic_lag_168h"] = (
    df["traffic_volume"]
    .reindex(
        df.index - pd.Timedelta(hours=168)
    )
    .values
)


# ============================================================
# LAG AVAILABILITY
# ============================================================

print("\nLag availability:")

print(
    "1-hour lag available:",
    df["traffic_lag_1h"].notna().sum()
)

print(
    "24-hour lag available:",
    df["traffic_lag_24h"].notna().sum()
)

print(
    "168-hour lag available:",
    df["traffic_lag_168h"].notna().sum()
)


# ============================================================
# RESET INDEX
# ============================================================

df = df.reset_index()


# ============================================================
# BASIC CLEANING
# ============================================================

df["holiday"] = (
    df["holiday"]
    .fillna("None")
)


# ============================================================
# TEMPORAL FEATURES
# ============================================================

df["hour"] = (
    df["date_time"].dt.hour
)

df["day_of_week"] = (
    df["date_time"].dt.dayofweek
)

df["day_name"] = (
    df["date_time"].dt.day_name()
)

df["month"] = (
    df["date_time"].dt.month
)

df["year"] = (
    df["date_time"].dt.year
)

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)


# ============================================================
# TEMPERATURE
# ============================================================

df["temp_celsius"] = (
    df["temp"] - 273.15
)


# ============================================================
# CREATE MODEL DATASET
# ============================================================

df_model = df.dropna(
    subset=[
        "traffic_lag_1h",
        "traffic_lag_24h",
        "traffic_lag_168h"
    ]
).copy()

print("\nFinal modeling observations:")
print(len(df_model))


# ============================================================
# FIGURE 1 — TRAFFIC OVER TIME
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["date_time"],
    df["traffic_volume"],
    linewidth=0.7
)

plt.xlabel("Date")
plt.ylabel("Traffic Volume")

plt.title(
    "Hourly Interstate Traffic Volume"
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES / "01_traffic_volume_over_time.png",
    dpi=250
)

plt.close()


# ============================================================
# FIGURE 2 — AVERAGE TRAFFIC BY HOUR
# ============================================================

hourly = (
    df
    .groupby("hour")["traffic_volume"]
    .mean()
)

plt.figure(figsize=(10, 6))

plt.plot(
    hourly.index,
    hourly.values,
    marker="o"
)

plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Volume")

plt.title(
    "Average Traffic Volume by Hour"
)

plt.xticks(range(24))

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES / "02_average_traffic_by_hour.png",
    dpi=250
)

plt.close()


# ============================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

split_index = int(
    len(df_model) * 0.80
)

train = df_model.iloc[
    :split_index
].copy()

test = df_model.iloc[
    split_index:
].copy()


print("\nTraining observations:")
print(len(train))

print("\nTesting observations:")
print(len(test))

print("\nTraining period:")
print(
    train["date_time"].min(),
    "to",
    train["date_time"].max()
)

print("\nTesting period:")
print(
    test["date_time"].min(),
    "to",
    test["date_time"].max()
)


# ============================================================
# TARGET
# ============================================================

TARGET = "traffic_volume"


# ============================================================
# BASE FEATURES
# ============================================================

FEATURES_BASE = [

    "holiday",

    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",

    "weather_main",
    "weather_description",

    "hour",
    "day_of_week",
    "month",
    "year",
    "is_weekend"
]


# ============================================================
# TIME-ALIGNED LAG FEATURES
# ============================================================

FEATURES_LAG = FEATURES_BASE + [

    "traffic_lag_1h",
    "traffic_lag_24h",
    "traffic_lag_168h"
]


# ============================================================
# CATEGORICAL VARIABLES
# ============================================================

categorical_features = [

    "holiday",
    "weather_main",
    "weather_description"
]


numeric_features_base = [
    x
    for x in FEATURES_BASE
    if x not in categorical_features
]


numeric_features_lag = [
    x
    for x in FEATURES_LAG
    if x not in categorical_features
]


# ============================================================
# PREPROCESSOR
# ============================================================

def create_preprocessor(
    numeric_features
):

    numeric_transformer = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )

        ]
    )

    categorical_transformer = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )

        ]
    )

    return ColumnTransformer(

        transformers=[

            (
                "num",
                numeric_transformer,
                numeric_features
            ),

            (
                "cat",
                categorical_transformer,
                categorical_features
            )

        ]
    )


# ============================================================
# MODELS
# ============================================================

models = {

    "Linear Regression":

        LinearRegression(),

    "Random Forest":

        RandomForestRegressor(

            n_estimators=150,

            max_depth=20,

            min_samples_leaf=2,

            random_state=42,

            n_jobs=-1
        ),

    "Gradient Boosting":

        GradientBoostingRegressor(

            n_estimators=150,

            learning_rate=0.05,

            max_depth=5,

            random_state=42
        )
}


# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(

    model_name,

    model,

    X_train,

    y_train,

    X_test,

    y_test,

    preprocessor

):

    print(
        f"\nTraining: {model_name}"
    )

    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                model
            )

        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print(
        f"MAE: {mae:.2f}"
    )

    print(
        f"RMSE: {rmse:.2f}"
    )

    print(
        f"R²: {r2:.4f}"
    )

    return (
        pipeline,
        predictions,
        mae,
        rmse,
        r2
    )


# ============================================================
# STORAGE
# ============================================================

results = {}

trained_models = {}

predictions_storage = {}


# ============================================================
# RUN BASE MODELS
# ============================================================

print("\n============================================")
print("MODELS WITHOUT LAG FEATURES")
print("============================================")


X_train = train[
    FEATURES_BASE
]

y_train = train[
    TARGET
]

X_test = test[
    FEATURES_BASE
]

y_test = test[
    TARGET
]


for model_name, model in models.items():

    preprocessor = create_preprocessor(
        numeric_features_base
    )

    (
        pipeline,
        predictions,
        mae,
        rmse,
        r2
    ) = evaluate_model(

        model_name,

        model,

        X_train,

        y_train,

        X_test,

        y_test,

        preprocessor
    )

    results[
        (
            "Base",
            model_name
        )
    ] = {

        "MAE": mae,
        "RMSE": rmse,
        "R2": r2

    }

    trained_models[
        f"Base_{model_name}"
    ] = pipeline

    predictions_storage[
        f"Base_{model_name}"
    ] = predictions


# ============================================================
# RUN TIME-ALIGNED LAG MODELS
# ============================================================

print("\n============================================")
print("MODELS WITH TIME-ALIGNED LAG FEATURES")
print("============================================")


X_train = train[
    FEATURES_LAG
]

X_test = test[
    FEATURES_LAG
]


for model_name, model in models.items():

    preprocessor = create_preprocessor(
        numeric_features_lag
    )

    (
        pipeline,
        predictions,
        mae,
        rmse,
        r2
    ) = evaluate_model(

        model_name,

        model,

        X_train,

        y_train,

        X_test,

        y_test,

        preprocessor
    )

    results[
        (
            "Time_Aligned_Lags",
            model_name
        )
    ] = {

        "MAE": mae,
        "RMSE": rmse,
        "R2": r2

    }

    trained_models[
        f"Lag_{model_name}"
    ] = pipeline

    predictions_storage[
        f"Lag_{model_name}"
    ] = predictions


# ============================================================
# RESULTS TABLE
# ============================================================

results_rows = []

for (
    feature_set,
    model_name
), metrics in results.items():

    results_rows.append({

        "Feature_Set":
            feature_set,

        "Model":
            model_name,

        "MAE":
            metrics["MAE"],

        "RMSE":
            metrics["RMSE"],

        "R2":
            metrics["R2"]

    })


results_df = pd.DataFrame(
    results_rows
)

results_df = (
    results_df
    .sort_values("RMSE")
)


results_df.to_csv(

    TABLES
    / "model_performance_time_aligned.csv",

    index=False
)


print("\n============================================")
print("MODEL COMPARISON")
print("============================================")

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# BEST MODEL
# ============================================================

best_row = (
    results_df
    .sort_values("RMSE")
    .iloc[0]
)

best_feature_set = (
    best_row["Feature_Set"]
)

best_model_name = (
    best_row["Model"]
)


if best_feature_set == "Time_Aligned_Lags":

    best_key = (
        "Lag_"
        + best_model_name
    )

else:

    best_key = (
        "Base_"
        + best_model_name
    )


best_model = trained_models[
    best_key
]

best_predictions = predictions_storage[
    best_key
]


print("\n============================================")
print("BEST MODEL")
print("============================================")

print(
    "Feature set:",
    best_feature_set
)

print(
    "Model:",
    best_model_name
)

print(
    f"MAE: {best_row['MAE']:.2f}"
)

print(
    f"RMSE: {best_row['RMSE']:.2f}"
)

print(
    f"R²: {best_row['R2']:.4f}"
)


# ============================================================
# PREDICTION RESULTS
# ============================================================

residuals = (
    y_test.values
    - best_predictions
)


prediction_results = pd.DataFrame({

    "date_time":
        test["date_time"].values,

    "actual_traffic_volume":
        y_test.values,

    "predicted_traffic_volume":
        best_predictions,

    "residual":
        residuals

})


prediction_results.to_csv(

    TABLES
    / "prediction_results_time_aligned.csv",

    index=False
)


# ============================================================
# ACTUAL VS PREDICTED
# ============================================================

plot_n = min(
    1000,
    len(y_test)
)


plt.figure(
    figsize=(12, 6)
)

plt.plot(

    y_test.iloc[
        :plot_n
    ].values,

    label="Actual"
)

plt.plot(

    best_predictions[
        :plot_n
    ],

    label="Predicted"
)


plt.xlabel(
    "Test Observation"
)

plt.ylabel(
    "Traffic Volume"
)

plt.title(
    "Actual vs Predicted Traffic Volume"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    FIGURES
    / "03_actual_vs_predicted_time_aligned.png",

    dpi=250
)

plt.close()


# ============================================================
# RESIDUAL ANALYSIS
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.scatter(

    best_predictions,

    residuals,

    s=8,

    alpha=0.4
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel(
    "Predicted Traffic Volume"
)

plt.ylabel(
    "Residual"
)

plt.title(
    "Residual Analysis"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    FIGURES
    / "04_residual_analysis_time_aligned.png",

    dpi=250
)

plt.close()


# ============================================================
# MODEL COMPARISON FIGURE
# ============================================================

pivot_rmse = results_df.pivot(

    index="Model",

    columns="Feature_Set",

    values="RMSE"

)


pivot_rmse.plot(

    kind="bar",

    figsize=(10, 6)
)


plt.ylabel(
    "RMSE"
)

plt.title(
    "Model Performance Comparison"
)

plt.xticks(
    rotation=0
)

plt.grid(
    axis="y",

    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    FIGURES
    / "05_model_comparison_time_aligned.png",

    dpi=250
)

plt.close()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

if best_model_name in [

    "Random Forest",

    "Gradient Boosting"

]:

    model_object = (
        best_model
        .named_steps["model"]
    )

    preprocessor_object = (
        best_model
        .named_steps["preprocessor"]
    )

    feature_names = (
        preprocessor_object
        .get_feature_names_out()
    )

    importances = (
        model_object
        .feature_importances_
    )

    importance_df = pd.DataFrame({

        "Feature":
            feature_names,

        "Importance":
            importances

    })

    importance_df = (

        importance_df

        .sort_values(

            "Importance",

            ascending=False

        )

        .head(20)

    )


    importance_df.to_csv(

        TABLES
        / "feature_importance_time_aligned.csv",

        index=False

    )


    plt.figure(
        figsize=(11, 7)
    )


    plt.barh(

        importance_df[
            "Feature"
        ][::-1],

        importance_df[
            "Importance"
        ][::-1]

    )


    plt.xlabel(
        "Importance"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top Features — Time-Aligned Model"
    )

    plt.tight_layout()


    plt.savefig(

        FIGURES
        / "06_feature_importance_time_aligned.png",

        dpi=250

    )

    plt.close()


# ============================================================
# ERROR BY HOUR
# ============================================================

error_df = test[
    [
        "date_time"
    ]
].copy()

error_df[
    "actual"
] = y_test.values

error_df[
    "predicted"
] = best_predictions

error_df[
    "absolute_error"
] = np.abs(

    error_df["actual"]
    -
    error_df["predicted"]

)

error_df[
    "hour"
] = (
    error_df["date_time"]
    .dt.hour
)


hour_error = (

    error_df

    .groupby("hour")

    .agg(

        MAE=(
            "absolute_error",
            "mean"
        ),

        Mean_Actual=(
            "actual",
            "mean"
        )

    )

    .reset_index()

)


hour_error.to_csv(

    TABLES
    / "error_by_hour.csv",

    index=False

)


plt.figure(
    figsize=(10, 6)
)

plt.plot(

    hour_error["hour"],

    hour_error["MAE"],

    marker="o"

)

plt.xlabel(
    "Hour of Day"
)

plt.ylabel(
    "Mean Absolute Error"
)

plt.title(
    "Prediction Error by Hour of Day"
)

plt.xticks(
    range(24)
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()


plt.savefig(

    FIGURES
    / "07_error_by_hour.png",

    dpi=250

)

plt.close()


# ============================================================
# HOURLY TRAFFIC SUMMARY
# ============================================================

hourly_summary = (

    df

    .groupby("hour")

    .agg(

        Average_Traffic=(
            "traffic_volume",
            "mean"
        ),

        Maximum_Traffic=(
            "traffic_volume",
            "max"
        ),

        Minimum_Traffic=(
            "traffic_volume",
            "min"
        )

    )

    .reset_index()

)


hourly_summary.to_csv(

    TABLES
    / "hourly_traffic_summary_time_aligned.csv",

    index=False

)


# ============================================================
# LAG COVERAGE SUMMARY
# ============================================================

lag_summary = pd.DataFrame({

    "Feature": [

        "traffic_lag_1h",

        "traffic_lag_24h",

        "traffic_lag_168h"

    ],

    "Available_Observations": [

        df[
            "traffic_lag_1h"
        ].notna().sum(),

        df[
            "traffic_lag_24h"
        ].notna().sum(),

        df[
            "traffic_lag_168h"
        ].notna().sum()

    ],

    "Missing_Observations": [

        df[
            "traffic_lag_1h"
        ].isna().sum(),

        df[
            "traffic_lag_24h"
        ].isna().sum(),

        df[
            "traffic_lag_168h"
        ].isna().sum()

    ]

})


lag_summary.to_csv(

    TABLES
    / "lag_coverage.csv",

    index=False

)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n============================================")
print("PROJECT 4 — FINAL MODEL COMPLETE")
print("============================================")

print(
    "\nOriginal records:",
    len(
        pd.read_csv(
            DATA_FILE
        )
    )
)

print(
    "Unique timestamp records:",
    len(df)
)

print(
    "Modeling records:",
    len(df_model)
)

print(
    "Training records:",
    len(train)
)

print(
    "Testing records:",
    len(test)
)

print(
    "\nBest model:",
    best_model_name
)

print(
    "Feature set:",
    best_feature_set
)

print(
    f"MAE: {best_row['MAE']:.2f}"
)

print(
    f"RMSE: {best_row['RMSE']:.2f}"
)

print(
    f"R²: {best_row['R2']:.4f}"
)

print(
    "\nResults saved to:"
)

print(
    TABLES
)

print(
    FIGURES
)