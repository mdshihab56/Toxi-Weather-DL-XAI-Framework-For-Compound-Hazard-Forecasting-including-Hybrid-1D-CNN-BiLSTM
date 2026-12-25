# ToxiWeather-BD-DL-XAI Framework
<img width="1278" height="640" alt="Toxi Weather BD DL XAI Framework (72dpi)" src="https://github.com/user-attachments/assets/26f35e4a-05e7-4f56-ad1a-5f214ae84826" />


**Physics-informed Deep Learning & Explainable AI (XAI) framework for forecasting compound heatwave and toxic air pollution hazards in Bangladesh using 1D-CNN + BiLSTM + Self-Attention, Monte Carlo Dropout, SHAP, and an interactive Plotly/Gradio simulator.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM%20%7C%20CatBoost-006600)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-7C3AED)](https://shap.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Live%20Dashboard-F97316)](https://www.gradio.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-16A34A.svg)](LICENSE)

---

## Table of Contents

1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [Mathematical Formulation](#2-mathematical-formulation)
3. [Data Acquisition & Feature Engineering Operations](#3-data-acquisition--feature-engineering-operations)
4. [Deep Learning Architecture & Uncertainty Quantification](#4-deep-learning-architecture--uncertainty-quantification)
5. [Classical ML Benchmarks & Evaluation Metrics](#5-classical-ml-benchmarks--evaluation-metrics)
6. [Explainable AI (XAI) Methodology](#6-explainable-ai-xai-methodology)
7. [Interactive Dashboard & What-If Simulator](#7-interactive-dashboard--what-if-simulator)
8. [Publication-Grade Visualization Suite (300 DPI)](#8-publication-grade-visualization-suite-300-dpi)
9. [Repository Structure & Quick Start](#9-repository-structure--quick-start)
10. [Production Deployment Roadmap](#10-production-deployment-roadmap)
11. [Data Attribution, Author & Citation](#11-data-attribution-author--citation)

---

## 1. Executive Summary & Problem Statement

In Bangladesh, particularly across the Dhaka–Gazipur–Narayanganj industrial corridor, extreme meteorological stress and severe air pollution do not occur independently. During winter, atmospheric temperature inversions and low wind speeds trap brick-kiln and vehicular emissions (PM<sub>2.5</sub>, NO<sub>2</sub>, SO<sub>2</sub>). During the pre-monsoon season, extreme **wet-bulb heatwaves** overlap with elevated particulate and ozone loads, impairing human thermoregulation while simultaneously triggering acute cardiopulmonary inflammation.

Conventional forecasting systems predict **Air Quality Index (AQI)** or **ambient temperature** in isolation, missing the non-linear compounding risk to human life.

**ToxiWeather-BD-DL-XAI** addresses this gap through a fully reproducible, 100% Google Colab-compatible research pipeline that:
* Defines a physics-informed **Lethal Exposure Index (LEI)** capturing both individual and synergistic weather-toxin risks.
* Benchmarks four gradient-boosting/ensemble baselines against a **Hybrid 1D-CNN + BiLSTM + Multi-Head Self-Attention** deep learning architecture.
* Quantifies multi-horizon (7-day) forecast uncertainty via **Monte Carlo Dropout** (80% and 95% confidence bands).
* Opens the black box with **SHAP (SHapley Additive exPlanations)** to attribute extreme hazard days to specific meteorological and chemical drivers.
* Deploys a live, interactive **Gradio + Plotly** national telemetry dashboard and **"What-If" Hazard Simulator** covering 10 major Bangladeshi cities.

---

## 2. Mathematical Formulation

### 2.1 Wet-Bulb Temperature (T<sub>w</sub>) - Stull's Formula
Ambient air temperature (T) alone underestimates lethal heat stress in humid tropical climates like Bangladesh. We compute **Wet-Bulb Temperature (T<sub>w</sub>)** in °C from dry-bulb temperature T (°C) and relative humidity RH (%) using Stull's empirical equation:

$$
T_w = T \cdot \arctan\left(0.151977\sqrt{RH + 8.313659}\right) + \arctan(T + RH) - \arctan(RH - 1.676331) + 0.00391838\,(RH)^{3/2}\arctan(0.023101\,RH) - 4.686035
$$

*Physiological significance:* Above T<sub>w</sub> ≈ 28 °C, prolonged outdoor exertion becomes hazardous; approaching 31–32 °C, evaporative cooling via sweating begins to fail.

### 2.2 Normalized Multi-Pollutant Toxicity Score (S<sub>tox</sub>)
To capture multi-pollutant lethality rather than relying solely on PM<sub>2.5</sub>, four primary hazardous pollutants are normalized against severe WHO acute exposure thresholds and weighted by cardiopulmonary impact:

$$
S_{\text{tox}} = 100 \times \left[ 0.45 \cdot \text{clip}\left(\frac{\text{PM}_{2.5}}{150}, 0, 1\right) + 0.20 \cdot \text{clip}\left(\frac{\text{NO}_2}{100}, 0, 1\right) + 0.20 \cdot \text{clip}\left(\frac{\text{SO}_2}{80}, 0, 1\right) + 0.15 \cdot \text{clip}\left(\frac{\text{O}_3}{140}, 0, 1\right) \right]
$$

where `clip(x, 0, 1) = min(max(x, 0), 1)` and all pollutant concentrations are measured in µg/m³.

### 2.3 Normalized Thermal Stress Score (S<sub>heat</sub>)
Thermal stress is linearly scaled between a comfortable baseline (18 °C T<sub>w</sub>) and critical wet-bulb heat stress (32 °C T<sub>w</sub>):

$$
S_{\text{heat}} = 100 \times \text{clip}\left(\frac{T_w - 18.0}{32.0 - 18.0}, 0, 1\right)
$$

### 2.4 Lethal Exposure Index (LEI)
The target variable combines toxicity, thermal stress, and a **non-linear synergistic interaction term** that amplifies the index when *both* heat and toxic air peak simultaneously:

$$
\text{LEI} = 0.45 \cdot S_{\text{tox}} + 0.35 \cdot S_{\text{heat}} + 0.20 \cdot \left(\frac{S_{\text{tox}} \times S_{\text{heat}}}{100}\right)
$$

| LEI Range | Hazard Classification | Public Health Interpretation |
| :---: | :--- | :--- |
| **0 – 29.9** | **LOW RISK** | Safe ambient conditions for general population |
| **30 – 54.9** | **MODERATE** | Elevated risk for children, elderly, and respiratory patients |
| **55 – 74.9** | **HIGH HAZARD** | Health warning; limit prolonged outdoor exposure |
| **75 – 100** | **SEVERE / LETHAL** | Acute compound cardiopulmonary and heat-stress emergency |

---

## 3. Data Acquisition & Feature Engineering Operations

### 3.1 Automated Multi-API Ingestion
The pipeline programmatically fetches and merges hourly time-series data with zero API keys required:
* **Meteorology:** Open-Meteo Historical Archive API (ERA5 Reanalysis) - `temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `surface_pressure`, `wind_speed_10m`, `wind_direction_10m`, `precipitation`.
* **Air Quality:** Open-Meteo Air Quality API (Copernicus CAMS Global) - `pm2_5`, `pm10`, `nitrogen_dioxide`, `sulphur_dioxide`, `carbon_monoxide`, `ozone`, `us_aqi`.
* **Alignment & Imputation:** Inner join on `Asia/Dhaka` timestamps followed by time-weighted linear interpolation (`interpolate(method="time")`).

### 3.2 Daily Peak-Hazard Aggregation
Hourly records are resampled to daily profiles (`resample("D")`) preserving worst-case exposure:
* **Daily Maximum (`max`):** `temperature_2m`, `wet_bulb_c`, `ozone`, `LEI`
* **Daily Sum (`sum`):** `precipitation`
* **Daily Mean (`mean`):** `relative_humidity_2m`, `wind_speed_10m`, `wind_direction_10m`, `surface_pressure`, `pm2_5`, `pm10`, `nitrogen_dioxide`, `sulphur_dioxide`

### 3.3 Domain-Specific Transformations
1. **Cyclical Calendar Encoding:** Preserves continuity between December 31 and January 1:

$$
\text{day}_{\sin} = \sin\left(\frac{2\pi \cdot d}{365.25}\right), \qquad \text{day}_{\cos} = \cos\left(\frac{2\pi \cdot d}{365.25}\right)
$$

2. **Wind-Vector Decomposition:** Resolves circular wind direction θ ∈ [0°, 360°) and wind speed v into orthogonal East-West (u) and North-South (v) transport vectors:

$$
\text{wind}_u = v \cdot \sin(\theta_{\text{rad}}), \qquad \text{wind}_v = v \cdot \cos(\theta_{\text{rad}})
$$

3. **Autoregressive Memory:** Lag features `LEI_lag_k` for k ∈ {1, 2, 3, 7} days, plus 7-day rolling mean `LEI_roll_7_mean` and 3-day rolling mean `pm25_roll_3_mean`.
4. **Leakage-Free Chronological Split:** Strictly partitioned into **80% chronological training** and **20% unseen future testing** without shuffling. All `MinMaxScaler` parameters are fit exclusively on the training partition.

---

## 4. Deep Learning Architecture & Uncertainty Quantification

### 4.1 System Pipeline

```text
Open-Meteo APIs (ERA5 Weather + CAMS Air Quality)
        │
        ▼
Physics-Informed Feature Engineering (Tw, Wind u/v, Cyclical Time, Lags, LEI)
        │
        ├──► 300-DPI Diagnostic Visuals (Wind Rose, Bivariate KDE, Clustermap)
        ├──► Classical ML Benchmarks (RF, XGBoost, LightGBM, CatBoost) + SHAP XAI
        └──► 3D Sliding Windows (14-Day Lookback × F Features)
                     │
                     ▼
        [1D-CNN (64, k=3)] ──► [MaxPool1D (2)] ──► [BiLSTM (64 units)]
                     │
                     ▼
        [Multi-Head Self-Attention (4 heads, d=32)] + [Residual LayerNorm]
                     │
                     ▼
        [GlobalAvgPool1D] ──► [MC Dropout (p=0.25, active at inference)]
                     │
                     ▼
        [Dense (32, ReLU)] ──► [Dense (7-Day Multi-Horizon LEI Output)]
                     │
                     ▼
        Interactive Gradio + Plotly Dashboard & What-If Simulator
```

### 4.2 Layer-by-Layer Operation
* **Input Tensor:** Shape `(batch_size, 14, F)` representing 14 consecutive days of engineered multivariate telemetry.
* **1D Convolutional Layer (`Conv1D` + `MaxPooling1D`):** Extracts localized, short-term temporal motifs such as sudden 3-day smog spikes or abrupt pressure drops.
* **Bidirectional LSTM (`BiLSTM`):** Processes the compressed sequence forward and backward to capture asymmetric atmospheric buildup and post-rainfall washout dynamics.
* **Multi-Head Self-Attention + Residual `LayerNormalization`:** Dynamically weights which historical days within the 14-day window carry the highest predictive signal for the upcoming 7 days.
* **Multi-Horizon Output:** Simultaneously predicts days `t+1` through `t+7` in a single forward pass, avoiding recursive error accumulation.

### 4.3 Monte Carlo Dropout Uncertainty Quantification
Instead of disabling dropout during inference, we keep `Dropout(0.25, training=True)` active and execute M = 50 stochastic forward passes (M = 30 in live dashboard mode). For each forecast horizon h ∈ {1, ..., 7}, the predictive mean and epistemic standard deviation are:

$$
\hat{\mu}_h = \frac{1}{M}\sum_{m=1}^{M} \hat{y}_{h}^{(m)}, \qquad \hat{\sigma}_h = \sqrt{\frac{1}{M}\sum_{m=1}^{M}\left(\hat{y}_{h}^{(m)} - \hat{\mu}_h\right)^2}
$$

Calibrated **80%** and **95%** prediction confidence intervals are then constructed as:

```math
\mathrm{CI}_{80\%} = \hat{\mu}_h \pm 1.28\,\hat{\sigma}_h, \quad \mathrm{CI}_{95\%} = \hat{\mu}_h \pm 1.96\,\hat{\sigma}_h
```


---

## 5. Classical ML Benchmarks & Evaluation Metrics

To validate our deep learning architecture rigorously, four classical tabular baselines (**Random Forest**, **XGBoost**, **LightGBM**, **CatBoost**) are trained on the identical chronological split and evaluated using:

$$
\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}, \qquad \text{MAE} = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}
$$

*Update this table with your final Google Colab run outputs:*

| Model | Paradigm | RMSE | MAE | R<sup>2</sup> Score | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Random Forest | Bagging Ensemble | 4.1775 | 3.2191 | 0.8037 | 2.2667 |
| XGBoost | Gradient Boosting | 4.2679 | 3.2689 | 0.7951 | 1.3569 |
| LightGBM | Leaf-wise Boosting | 4.2883 | 3.2026 | 0.7931 | 0.2505 |
| CatBoost | Oblivious Trees | 4.2059 | 3.121 | 0.801 | 3.0481 |
| **Hybrid CNN-BiLSTM-Attention (Ours)** | **Deep Learning (7-Day)** | **6.8008** | **5.0457** | **0.5120** | **30.3823** |

---

## 6. Explainable AI (XAI) Methodology

Environmental warning systems require transparent attribution for policymakers and health authorities. We integrate **SHAP (`TreeExplainer`)** on our best-performing gradient-boosted baseline to decompose any prediction `f(x)` into additive feature contributions:

$$
f(x) = \phi_0 + \sum_{j=1}^{F} \phi_j
$$

where `φ_0` is the expected baseline LEI and `φ_j` is the exact Shapley value of feature `j`:
* **Global Attribution (`5_shap_beeswarm.png`):** Ranks all engineered features by mean absolute impact and reveals directional relationships (e.g., higher wind speed pushing LEI downward).
* **Local Extreme-Event Attribution (`6_shap_waterfall_extreme_day.png`):** Automatically isolates the single most lethal day in the test set and decomposes how each meteorological and chemical variable pushed the LEI to its peak.

---

## 7. Interactive Dashboard & What-If Simulator

**Cell 7** launches a minimalist, responsive **Gradio + Plotly** web application directly from Google Colab with a shareable `gradio.live` link:

* **10-City National Coverage:** Dhaka, Gazipur, Narayanganj, Chattogram, Sylhet, Rajshahi, Khulna, Rangpur, Barishal, and Mymensingh.
* **In-Memory API Caching (`CITY_CACHE`):** Fetches the last 25 days of live Open-Meteo telemetry once per city; subsequent slider adjustments and tab switches execute in milliseconds.
* **Real-Time "What-If" Hazard Simulator:** Interactive sliders for **Heatwave Offset** (ΔT ∈ [-3 °C, +6 °C], scaling wet-bulb by 0.72 × ΔT) and **PM<sub>2.5</sub> Surge** ([-50%, +100%]) recompute `LEI` and run 30 live Monte Carlo Dropout passes through the trained CNN-BiLSTM-Attention model.
* **Multi-Tab Interactive Analytics:**
  1. **7-Day Forecast:** Spline-smoothed Plotly fan chart with 80%/95% confidence bands, tabular breakdown, and **one-click CSV export**.
  2. **Pollutant Breakdown:** Live PM<sub>2.5</sub>, PM<sub>10</sub>, NO<sub>2</sub>, SO<sub>2</sub>, and O<sub>3</sub> concentrations plotted as percentages of WHO 24-hour safe guidelines.
  3. **City Comparator:** Side-by-side 7-day LEI forecast trajectories for any two Bangladeshi cities.

---

## 8. Publication-Grade Visualization Suite (300 DPI)

All analytical figures are automatically exported at `300 DPI` for academic posters and IEEE manuscripts:

| File Name | Visualization Type | Analytical Purpose |
| :--- | :--- | :--- |
| `1_dhaka_wind_pollution_rose.png` | Polar Wind-Pollution Rose | Maps mean PM<sub>2.5</sub> across 16 compass sectors to identify upwind industrial/brick-kiln sources |
| `2_compound_hazard_kde.png` | Bivariate Joint KDE Contour | Visualizes seasonal overlap between Wet-Bulb heat (T<sub>w</sub>) and severe PM<sub>2.5</sub> |
| `3_weather_toxin_clustermap.png` | Hierarchical Correlation Clustermap | Groups meteorological variables with the specific toxins they amplify |
| `4_lei_forecast_fan_chart.png` | Multi-Horizon Uncertainty Fan Chart | Displays 14-day history, 7-day CNN-BiLSTM-Attention forecast, and 80%/95% MC-Dropout bands |
| `5_shap_beeswarm.png` | SHAP Global Beeswarm | Ranks global feature importance and directional impact on next-day LEI |
| `6_shap_waterfall_extreme_day.png` | SHAP Local Waterfall | Explains the exact feature contributions behind the single most lethal test day |
| `7_model_benchmark_radar.png` | Polar Multi-Model Radar Chart | Compares all 5 models across normalized R<sup>2</sup>, RMSE, MAE, and training speed |

---
### Dhaka wind pollution rose
<img width="1368" height="999" alt="1_dhaka_wind_pollution_rose" src="https://github.com/user-attachments/assets/c243c274-1658-4672-b5a8-b5f25004cd76" />

### Compound hazard KDE
<img width="1468" height="1212" alt="2_compound_hazard_kde" src="https://github.com/user-attachments/assets/42dafd75-2e93-40b8-b619-131ecc532fe3" />

### Weather toxin clustermap
<img width="1606" height="1366" alt="3_weather_toxin_clustermap" src="https://github.com/user-attachments/assets/ed345988-4657-4b0c-a2d3-6ad302720be2" />

### LEI forecast chart
<img width="1817" height="774" alt="4_lei_forecast_fan_chart" src="https://github.com/user-attachments/assets/726baafa-187a-4f2d-907f-a719f6a86259" />

### SHAP beeswarm
<img width="1418" height="894" alt="5_shap_beeswarm" src="https://github.com/user-attachments/assets/10b9cf36-4779-4622-9c24-ed6eae1f10ad" />

### SHAP waterfall extreme days
<img width="1252" height="923" alt="6_shap_waterfall_extreme_day" src="https://github.com/user-attachments/assets/d5c62ca4-2e21-469d-aeeb-0806afca6505" />

### Model benchmark radar
<img width="1530" height="1026" alt="7_model_benchmark_radar" src="https://github.com/user-attachments/assets/2dbca2a7-dc26-4aa5-89b5-b046d2a98e19" />


---
## 9. Repository Structure & Quick Start

```text
ToxiWeather-BD-DL-XAI/
├── ToxiWeather_BD_DL_XAI.ipynb           # End-to-end 7-cell Google Colab research notebook
├── figures/                              # Auto-generated 300-DPI publication figures
│   ├── 1_dhaka_wind_pollution_rose.png
│   ├── 2_compound_hazard_kde.png
│   ├── 3_weather_toxin_clustermap.png
│   ├── 4_lei_forecast_fan_chart.png
│   ├── 5_shap_beeswarm.png
│   ├── 6_shap_waterfall_extreme_day.png
│   └── 7_model_benchmark_radar.png
├── LICENSE                              # MIT License
└── README.md                            # Complete technical documentation
```
---
### Data Flow & Processing Diagram
<img width="5668" height="5324" alt="mdshihab56-toxi-weather-dl-xai-framework-for-compound-hazard-forecasting-including-hybrid-1d-cnn-bilstm-diagram (1)" src="https://github.com/user-attachments/assets/1ead21aa-2bdd-46dc-bbb8-c9c9e3f06c5c" />


### Running in Google Colab
1. Open `ToxiWeather_BD_DL_XAI.ipynb` in **Google Colab** (CPU or T4 GPU runtime).
2. Execute **Cells 1–6** sequentially:
   * **Cell 1:** Multi-API ingestion (Open-Meteo ERA5 + CAMS) and physics-informed `LEI` computation.
   * **Cell 2:** Exports 300-DPI diagnostic plots (`1`–`3`).
   * **Cell 3:** Daily resampling, cyclical/wind-vector encoding, lag engineering, and chronological split.
   * **Cell 4:** Trains and benchmarks RF, XGBoost, LightGBM, and CatBoost.
   * **Cell 5:** Trains the Hybrid 1D-CNN + BiLSTM + Self-Attention model and exports the 7-day fan chart (`4`).
   * **Cell 6:** Generates SHAP XAI plots (`5`–`6`) and the multi-model radar chart (`7`).
3. Execute **Cell 7** to launch the interactive **Gradio + Plotly** dashboard and obtain a live public `gradio.live` link.

---
###   Compound Heat & Toxic Hazard Intelligence Live WebUI using Gradio
<img width="1920" height="1080" alt="Screenshot (5316)" src="https://github.com/user-attachments/assets/9a3fffe5-3a9e-4ef2-89f9-09d98bc4a8b2" />

---
## 10. Production Deployment Roadmap

* **Serverless Web Deployment (Vercel + ONNX):** Export the trained Keras model to **ONNX** (`tf2onnx`) for lightweight inference via `onnxruntime` inside a Vercel FastAPI serverless function paired with a React/Next.js frontend.
* **National 64-District Spatial Scaling:** Extend training across all 64 districts of Bangladesh using spatiotemporal Graph Neural Networks (ST-GNNs).
* **Ground-Truth Calibration:** Fuse real-time Department of Environment (DoE) and WAQI ground-station telemetry with CAMS reanalysis data.

---

## 11. Data Attribution, Author & Citation

### Data Attribution
Meteorological and air quality datasets are retrieved via [Open-Meteo](https://open-meteo.com/) and the Copernicus Atmosphere Monitoring Service (CAMS) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

### Author & Citation
**Md. Shihab Sikder**  
Department of Computer Science & Engineering, 
Daffodil Institute of IT (DIIT), 
Dhaka, Bangladesh  
GitHub: [@mdshihab56](https://github.com/mdshihab56)
