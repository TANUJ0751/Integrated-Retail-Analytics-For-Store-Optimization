![Retail Analytics · Streamlit · Plotly · statsmodels](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#what-each-analysis-answers"><strong>Methods</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Retail analytics and store optimization

Study weekly sales at several scales, from individual observations to store groups and seasonal forecasts. The Streamlit dashboard uses the prepared [merged dataset](merged_retail_dataset.csv).

## Inside the sales data

The [prepared file](merged_retail_dataset.csv) contains **421,570 rows** across **45 stores** and **143 weekly dates** from 5 February 2010 to 26 October 2012. The banner plots the sum of weekly sales for each date.

| Level | What the app computes |
| --- | --- |
| Store and department observation | A global sales z-score. The absolute threshold of 3 flags 8,848 rows in this file. |
| Store | Average sales, store size, average CPI and average unemployment feed the clustering step. |
| Week | Sales for the selected store and department form the weekly series used for decomposition and forecasting. |

An outlier belongs to an individual observation. A cluster belongs to a store. Keep the level of aggregation in view when comparing the charts.

## What each analysis answers

![Weekly sales → Seasonal pattern → 20-step forecast](docs/assets/readme/workflow.svg)

| Question | Method in the dashboard |
| --- | --- |
| How do sales vary? | Distribution and average sales by store type |
| Which observations stand out? | Z-score screening |
| Is there an annual pattern? | Additive decomposition with a 52-week period |
| Which stores look alike? | Standardization followed by three-cluster K-means |
| How might the series continue? | Additive Holt-Winters forecast over 20 steps |

## Quickstart

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Start with the distribution and inspect the time span before reading a forecast. Seasonal estimates need enough observations for repeated cycles. The 52-week period assumes a regular weekly series. Check flagged observations against the source data before deciding whether to correct them.

Review [main.ipynb](main.ipynb) for preparation and [app.py](app.py) for chart and model settings. The cluster assignments describe stores and are separate from the time-series forecast.

Created by [Tanuj Jain](https://github.com/TANUJ0751).
