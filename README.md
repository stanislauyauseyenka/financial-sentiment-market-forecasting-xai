# Financial Sentiment Impact on Global Markets: An Explainable Machine Learning Methodology

An end-to-end **Natural Language Processing (NLP)** and **Explainable Machine Learning (XAI)** project developed during my **MSc in Data Analytics** at the **National College of Ireland (Dublin)**.

This study investigates whether macroeconomic news sentiment extracted via **FinBERT** improves next-day ($T+1$) price and directional forecasting across **six global financial assets**, combining tree-based ensembles (**XGBoost**, **Stacking**), **SHAP explainability**, and an out-of-sample **€1,000 portfolio backtest**.

---

## Research Objectives

1. **Hybrid ML vs. Baselines:** Test whether non-linear models combining FinBERT sentiment and technical indicators outperform conventional baselines (**Facebook Prophet** for regression; **Logistic Regression** for classification) out-of-sample.
2. **Explainable AI (SHAP):** Quantify the predictive influence of media sentiment relative to price and volume indicators, and evaluate behavioural finance patterns such as *"buy the rumour, sell the news"*.
3. **Economic Feasibility:** Assess whether statistical gains in directional accuracy translate into real outperformance against a passive **Buy & Hold** strategy under the **Efficient Market Hypothesis (EMH)**.

---

## Data Sources & Feature Engineering

### Datasets (2021–2026)
* **Structured Market Data (`yfinance` API):** Daily OHLCV time series (~1,500 trading days) for six global assets:
  * **Equities:** FTSE 100, FTSE 250, S&P 500, NASDAQ
  * **FX & Commodities:** GBP/USD, Brent Crude Oil
* **Unstructured News Data (The Guardian Open Platform API):** Over **20,000 macroeconomic news articles** published between 2021 and 2026.

### Engineered Features & Leakage Prevention
* **NLP Sentiment (`FinBERT`):** Daily aggregated probabilities for positive (`Sentiment_Pos`), negative (`Sentiment_Neg`), and neutral (`Sentiment_Neu`) macroeconomic tone.
* **Topic Quality Audit (`Top2Vec`):** Used during EDA to verify macroeconomic relevance (e.g. Topic 0: *inflation, austerity, recession, monetary* — 523 articles), intentionally excluded from model inputs to avoid the Curse of Dimensionality.
* **Technical Indicators:** `Lagged_Return`, 5-day Simple Moving Average (`SMA_5`), and 14-day Relative Strength Index (`RSI_14`), alongside `Open`, `High`, `Low`, `Close`, and `Volume`.
* **Strict Leakage Control:** All features at day $T$ strictly predict day $T+1$ targets, validated exclusively with expanding-window **Time Series Split** cross-validation inside **Scikit-Learn Pipelines** (`StandardScaler`).

---

## Modelling Architecture

* **Regression ($T+1$ Closing Price):**
  * *Baseline:* Facebook Prophet (with FinBERT sentiment regressors)
  * *Models:* Optimised XGBoost, LARS (AutoML Top), and **Stacking Regressor** (XGBoost + Random Forest base learners with a LARS meta-model)
* **Binary Classification ($T+1$ Direction — Up/Down):**
  * *Baseline:* Logistic Regression
  * *Models:* XGBoost Classifier and **Stacking Classifier** (XGBoost + Random Forest base learners with a Logistic Regression meta-model)

---

## Key Results

### 1. Regression Performance (Out-of-Sample MAE)
The Stacking Ensemble substantially outperformed Prophet on stationary/range-bound assets (**Brent**, **FTSE 250**, **S&P 500**), while also highlighting a classic tree-model limitation: **level shifts** on **FTSE 100** and **NASDAQ** when test prices broke to record highs beyond the training range.

| Asset | Prophet (Baseline) | XGBoost (Optimised) | LARS (AutoML Top) | Stacking Ensemble |
| :--- | :---: | :---: | :---: | :---: |
| **Brent** | 13.44 | 2.14 | 2.04 | **2.02** |
| **FTSE 100** | **609.14** | 1,056.55 | 41,290.43 | 804.13 |
| **FTSE 250** | 1,132.37 | 193.40 | 131.95 | **130.41** |
| **GBP/USD** | 0.02 | **0.00** | **0.00** | 0.01 |
| **NASDAQ** | 2,929.08 | 2,879.89 | **206.12** | 1,936.23 |
| **S&P 500** | 801.08 | 700.46 | 41.46 | **41.17** |

![Next-Day Price Prediction Grid](images/regression_grid.png)

### 2. Directional Classification ($T+1$)
Out-of-sample accuracies ranged between **50.85% and 54.27%**, with XGBoost capturing non-linear patterns on **FTSE 100 (53.92%, F1: 0.5946)** and Logistic Regression leading on **GBP/USD (54.27%)**. Diagnostic analysis also flagged majority-class bias (`Recall = 1.00`) during US bull markets (S&P 500, NASDAQ) and conservative under-prediction on FTSE 250.

| Asset | Best Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GBP/USD** | Logistic Regression | **54.27%** | 0.5286 | 0.2681 | 0.3558 |
| **FTSE 100** | XGBoost | **53.92%** | 0.5470 | 0.6513 | 0.5946 |
| **S&P 500** | Stacking Ensemble | 52.22% | 0.5205 | 1.0000 | 0.6847 |
| **Brent** | XGBoost | 51.88% | 0.5605 | 0.5500 | 0.5552 |
| **NASDAQ** | Logistic Reg. / Stacking | 51.88% | 0.5188 | 1.0000 | 0.6831 |
| **FTSE 250** | Stacking Ensemble | 50.85% | 0.5714 | 0.0548 | 0.1000 |

### 3. Explainable AI: Feature Importance & SHAP Findings
* **Sentiment Outperforms Traditional Indicators:** NLP sentiment ranked **#1 in XGBoost Feature Importance** for **FTSE 100**, **NASDAQ**, **Brent**, and **GBP/USD** (and #3 for FTSE 250), surpassing raw closing price and trading volume.
* **Global SHAP Impact:** On S&P 500, Mean Absolute SHAP for `Sentiment_Pos` (**0.1727**) exceeded `Lagged_Return` (**0.1442**); on FTSE 100, `Sentiment_Neg` (**0.1890**) more than doubled `Volume` (**0.0732**).
* **"Buy the Rumour, Sell the News":** SHAP summary plots revealed that extreme media optimism (`Sentiment_Pos`) consistently pushed predictions toward a next-day decline, capturing profit-taking once positive macro news is already priced in.

![XGBoost Feature Importance](images/feature_importance_grid.png)
![SHAP Summary Plots](images/shap_summary_grid.png)

### 4. Financial Backtesting (€1,000 Initial Capital)
An active long/cash XGBoost strategy was benchmarked against a passive **Buy & Hold** portfolio out-of-sample:

| Asset | Buy & Hold Final Capital | XGBoost AI Final Capital | Relative Performance |
| :--- | :---: | :---: | :---: |
| **FTSE 250** | €1,114.12 | €1,106.45 | -0.69% |
| **GBP/USD** | €984.67 | €977.10 | -0.77% |
| **NASDAQ** | €1,236.99 | €1,180.94 | -4.53% |
| **Brent** | €1,592.26 | €1,507.91 | -5.30% |
| **FTSE 100** | €1,168.03 | €1,075.83 | -7.89% |
| **S&P 500** | €1,192.05 | €1,064.87 | -10.67% |

![Portfolio Backtesting Grid](images/backtest_portfolio_grid.png)

**Key Takeaway:** While sentiment signals effectively mitigated drawdowns during volatile periods by rotating into cash, sitting out sharp recovery days reduced compounding returns in bull markets — empirically reinforcing the **Efficient Market Hypothesis (EMH)**.

---

## Tech Stack

* **Language:** Python
* **Data & APIs:** `pandas`, `numpy`, `yfinance`, The Guardian Open Platform API
* **NLP & Topic Modelling:** `FinBERT` (Hugging Face Transformers), `Top2Vec`
* **Machine Learning & Forecasting:** `scikit-learn` (Pipelines, `TimeSeriesSplit`, Stacking, LARS, Logistic Regression), `xgboost`, `prophet`
* **Explainability & Visualisation:** `shap`, `matplotlib`, `seaborn`

---

## Repository Structure

* `notebooks/01_data_extraction.ipynb` – Ingestion of market OHLCV data (`yfinance`) and 20,000+ macroeconomic news articles (The Guardian API).
* `notebooks/02_nlp_finbert_topic_modelling.ipynb` – FinBERT sentiment scoring and Top2Vec exploratory topic modelling.
* `notebooks/03_data_merging_feature_engineering.ipynb` – Alignment of daily sentiment with trading calendars, technical indicator computation, and $T+1$ target shifting.
* `notebooks/04_ml_forecasting_shap_backtesting.ipynb` – Time Series Split cross-validation, Prophet/XGBoost/Stacking modelling, SHAP explainability, and €1,000 portfolio backtesting.
* `images/` – Regression, Feature Importance, SHAP, and Backtest visualisations.
* `docs/` – Full research paper detailing methodology, experimental results, and backtesting analysis.

---

## Limitations & Future Work

* Predict **stationarised targets** (first differences or $T+1$ log-returns) to eliminate tree extrapolation ceilings on non-stationary price series.
* Conduct formal **feature ablation studies** (with vs. without FinBERT features) and evaluate class-imbalanced classifiers using **Matthews Correlation Coefficient (MCC)** and **Balanced Accuracy**.
* Incorporate realistic **transaction costs** (spread, slippage, stamp duty) and explore intraday news resolution.

---

## Author

**Stanislau Yauseyenka** – MSc Data Analytics Student (National College of Ireland) | BSc Economics & Statistics (University of Turin)  
[LinkedIn](https://www.linkedin.com/in/stanislau-yauseyenka-data)
