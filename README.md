# 🌬️ Wind Speed Forecasting using LSTM

An LSTM-based deep learning project for forecasting wind speed in Nanjing, China, using ERA5 reanalysis data.

## 📌 Project Overview

This project uses historical wind data to predict wind speed for the next 6-hour interval. It includes data preprocessing, LSTM model training, model evaluation, and an interactive Streamlit dashboard.

## 📊 Dataset

- **Source:** ERA5 Reanalysis Data
- **Location:** Nanjing, China
- **Period:** 2021–2026
- **Frequency:** 6-hour intervals
- **Observations:** 8,649
- **Features:**
  - U-component of wind at 10 meters (u10)
  - V-component of wind at 10 meters (v10)
  - Wind speed

## 🧠 Model Architecture

An LSTM (Long Short-Term Memory) neural network is used for time-series forecasting.

- **Input sequence:** 28 time steps
- **Input features:** 3
- **Forecast horizon:** 6 hours
- **Framework:** PyTorch

## 📈 Model Performance

Evaluation results on the held-out test dataset:

| Metric | Result |
|---|---:|
| MAE | 0.7092 m/s |
| RMSE | 0.9147 m/s |
| R² Score | 0.5519 |

## 🖥️ Dashboard

The project includes an interactive Streamlit dashboard with four pages:

1. **Overview** – Project information, dataset summary, and model performance.
2. **Historical Data** – Historical wind speed visualization.
3. **Model Analysis** – Actual vs. predicted comparison and training progress.
4. **Prediction** – Forecast generation for the next 6-hour interval.

## 📁 Project Structure

```text
wind-speed-prediction-lstm/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── best_lstm.pth
│
├── src/
│   ├── baseline.py
│   ├── check_data.py
│   ├── compare_models.py
│   ├── evaluate.py
│   ├── model.py
│   ├── prepare_data.py
│   ├── preprocess.py
│   ├── test_model.py
│   ├── train.py
│   └── visualize.py
│
├── web/
│   ├── app.py
│   ├── evaluation.py
│   ├── predict.py
│   └── test_predict.py
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd wind-speed-prediction-lstm
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🚀 Run the Dashboard

From the project root directory, run:

```bash
streamlit run web/app.py
```

The dashboard will open in your browser.

## ⚠️ Notes

- The raw ERA5 NetCDF dataset is not included in this repository.
- The prediction is based on the latest available ERA5 observation, not real-time weather data.
- The trained model and processed data are included to support dashboard functionality.

## 🛠️ Technologies

Python · PyTorch · LSTM · Pandas · NumPy · Scikit-learn · Plotly · Streamlit · ERA5