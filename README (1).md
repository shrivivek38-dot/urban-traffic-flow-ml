# Urban Traffic Flow Prediction Using Machine Learning

## Project Overview

This project develops and compares machine-learning regression models for predicting hourly urban traffic volume using temporal, weather, holiday, and time-aligned historical traffic features.

The analysis uses the Metro Interstate Traffic Volume dataset and focuses on a westbound I-94 traffic-volume monitoring location in the Minneapolis–St. Paul area.

The project emphasizes reproducible time-series modelling rather than random train/test splitting.

---

## Dataset

**Dataset:** Metro Interstate Traffic Volume

**Raw observations:** 48,204  
**Unique timestamps after duplicate removal:** 40,575  
**Final modelling observations:** 34,731

The original dataset contains:

- `holiday`
- `temp`
- `rain_1h`
- `snow_1h`
- `clouds_all`
- `weather_main`
- `weather_description`
- `date_time`
- `traffic_volume`

The raw dataset is not included in this repository. See `data/raw/README.md` for the dataset source and reproduction instructions.

---

## Objective

The main objective is to predict:

**Hourly traffic volume**

using:

1. Temporal characteristics
2. Weather conditions
3. Holiday information
4. Historical traffic observations

The project also compares models with and without historical traffic features to quantify their predictive contribution.

---

## Methodology

### 1. Data Cleaning

The dataset was:

- converted to a proper datetime format;
- sorted chronologically;
- checked for timestamp continuity;
- checked for duplicate timestamps;
- reduced from 48,204 raw rows to 40,575 unique timestamps by retaining one observation per duplicated timestamp.

The duplicate timestamp records contained repeated observations, so one record per timestamp was retained for the modelling workflow.

### 2. Feature Engineering

Temporal features:

- Hour of day
- Day of week
- Month
- Year
- Weekend indicator

Weather features:

- Temperature converted from Kelvin to Celsius
- Rain
- Snow
- Cloud cover
- Weather category
- Weather description

Historical traffic features were created using **time-aligned timestamp matching**, rather than simple row-based shifts:

- Traffic volume 1 hour earlier
- Traffic volume 24 hours earlier
- Traffic volume 168 hours earlier

If the corresponding historical timestamp was unavailable, the lag was treated as missing rather than substituting another observation.

### 3. Model Dataset

Rows without all three required time-aligned lag observations were excluded from the final lag-based modelling dataset.

Final modelling observations:

**34,731**

### 4. Train/Test Strategy

Because traffic data are time dependent, the observations were split chronologically:

- Training: **27,784 observations**
- Testing: **6,947 observations**

Training period:

`2012-10-09 09:00:00` → `2017-12-12 10:00:00`

Testing period:

`2017-12-12 11:00:00` → `2018-09-30 23:00:00`

No random shuffling was used.

---

## Machine-Learning Models

Three regression models were compared:

### Linear Regression

Used as an interpretable baseline.

### Random Forest Regressor

Used to model nonlinear relationships and interactions among traffic, temporal, and weather features.

### Gradient Boosting Regressor

Used as a second nonlinear ensemble model for comparison.

Each model was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R²

---

## Results

### Model Comparison

| Feature Set | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Base | Linear Regression | 1533.43 | 1755.51 | 0.1977 |
| Base | Random Forest | 270.32 | 467.32 | 0.9431 |
| Base | Gradient Boosting | 265.65 | 458.94 | 0.9452 |
| Time-Aligned Lags | Linear Regression | 321.00 | 481.09 | 0.9397 |
| Time-Aligned Lags | Gradient Boosting | 162.29 | 248.81 | 0.9839 |
| **Time-Aligned Lags** | **Random Forest** | **153.23** | **242.80** | **0.9847** |

### Best Model

**Random Forest with time-aligned historical traffic features**

- **MAE:** 153.23 vehicles/hour
- **RMSE:** 242.80 vehicles/hour
- **R²:** 0.9847

The model explains approximately 98.47% of the variance in the held-out traffic-volume observations.

MAE indicates that the model's average absolute prediction error is approximately 153 vehicles/hour on the test period.

---

## Key Findings

### 1. Historical traffic is highly predictive

Adding time-aligned historical traffic features substantially improved predictive performance.

For Random Forest:

- Without lag features: **R² = 0.9431**
- With time-aligned lags: **R² = 0.9847**

This corresponds to an improvement of approximately **4.16 percentage points in R²**.

### 2. Weekly historical traffic was the strongest model feature

Feature-importance analysis showed that the **168-hour historical traffic feature** had the highest predictive importance in the final Random Forest model.

The important features were dominated by historical traffic and time-of-day information.

This indicates strong weekly and short-term persistence in traffic-volume patterns at the study location.

Feature importance represents predictive contribution within the fitted model and should not be interpreted as causal influence.

### 3. Traffic varies strongly by time of day

The hourly traffic profile showed substantial differences between low-volume nighttime periods and higher-volume daytime periods.

This strong temporal structure helps explain the importance of hour-of-day information in the models.

### 4. Prediction error varies by hour

The error-by-hour analysis showed that model performance is not uniform throughout the day.

The lowest MAE values occurred during low-volume overnight periods, while larger errors occurred during several daytime/evening periods and traffic-transition periods.

---

## Visualizations

The analysis generates figures including:

- Hourly traffic volume over time
- Average traffic volume by hour
- Actual vs. predicted traffic volume
- Residual analysis
- Model performance comparison
- Feature importance
- Prediction error by hour

---

## Repository Structure

```text
urban-traffic-flow-ml/
│
├── README.md
├── requirements.txt
│
├── data/
│   └── raw/
│       └── README.md
│
├── src/
│   └── traffic_ml.py
│
└── results/
    ├── figures/
    └── tables/
```

---

## Reproducibility

1. Download the Metro Interstate Traffic Volume dataset from the official UCI Machine Learning Repository.
2. Place the CSV file in:

```text
data/raw/Metro_Interstate_Traffic_Volume.csv
```

3. Install the required Python packages:

```bash
pip install -r requirements.txt
```

4. Run:

```bash
python src/traffic_ml.py
```

The script creates the modelling results and figures under:

```text
results/
```

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## Project Focus

**Transportation Engineering + Data Analytics + Machine Learning**

The project demonstrates how historical traffic conditions, temporal patterns, and environmental variables can be combined with machine-learning regression models for urban traffic-volume prediction.
