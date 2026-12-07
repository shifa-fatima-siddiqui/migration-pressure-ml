# Climate-Induced Migration Pressure Prediction (India)

**Live Dashboard:** https://migration-pressure-ml-3efncpe4knwxqrcjcqvypc.streamlit.app/

## Overview
This project estimates district-level migration risk across **640 Indian districts** using machine learning by integrating climate, agricultural, poverty, and demographic data.

## Problem Statement
There is no direct district-level dataset available to measure migration pressure in India. This project constructs a composite proxy index (`migration_pressure_score`, 0–1) from multi-domain indicators and classifies districts into **Low**, **Medium**, and **High** risk categories.

## Dataset Sources
- **Census PCA 2011** (`data/raw/census.xlsx`) — demographic pressure (`worker_ratio`, `marginal_worker_rate`)
- **IMD Rainfall Data 1901–2017** (`data/raw/rainfall.csv`) — climate instability (`rainfall_cv`, `drought_freq`, `flood_freq`)
- **Agriculture Data 2000–2011** (`data/raw/agriculture.csv`) — crop yield and production variability (`yield_cv`, `production_std`)
- **MPI / NFHS 2015–16** (`data/raw/mpi.xlsx`) — multidimensional poverty indicators (`mpi`, `headcount_ratio`)

## Features & Target Engineering
- **9 engineered & imputed ML features** across climate, agriculture, poverty, and demographics
- Weighted composite **Migration Pressure Score (0–1)**:
  - Climate instability: `0.35`
  - Agriculture stress: `0.25`
  - Poverty index: `0.25`
  - Demographic pressure: `0.15`
- Quantile-based risk tiers (`Low`, `Medium`, `High`)

## Model & Results
- **Linear Regression** (baseline)
- **Random Forest Regressor** (final model, saved at `models/random_forest_model.pkl`):
  - **R²:** `0.903`
  - **RMSE:** `0.021`
  - **MAE:** `0.016`
- **Top Feature Importances:** Multidimensional Poverty Index (`45.2%`), MPI headcount ratio (`26.7%`), flood frequency (`10.4%`), and rainfall variability (`6.6%`).

## Dashboard (`dashboard.py`)
Interactive Streamlit dashboard featuring:
- State & district selector with Migration Pressure Score, Risk Category, and National Rank
- Component score breakdown (Climate, Agriculture, Poverty, Demographics)
- Score distribution histogram and Random Forest feature importance chart
- Top 10 highest-pressure and lowest-pressure districts tables

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit, Joblib

## How to Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run dashboard.py
```
