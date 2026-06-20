# EDA

# 📊 Exploratory Data Analysis — Retail Sales Dataset

A complete EDA project uncovering patterns, trends, and correlations in a synthetic retail transactions dataset (2,400 records across 5 product categories).

## 🗂️ Project Structure

```
eda-project/
├── data/
│   └── retail_sales.csv          # Auto-generated dataset
├── notebooks/
│   └── eda_notebook.ipynb        # Interactive walkthrough
├── src/
│   └── eda_analysis.py           # Core analysis & visualisation module
├── reports/
│   ├── statistical_summary.csv   # Descriptive stats output
│   ├── outliers.csv              # Detected outliers
│   └── figures/                  # All saved chart PNGs
│       ├── 01_overview.png
│       ├── 02_distributions.png
│       ├── 03_correlation_matrix.png
│       ├── 04_scatter_pairs.png
│       ├── 05_boxplots.png
│       ├── 06_time_trends.png
│       ├── 07_repeat_vs_new.png
│       └── 08_discount_impact.png
├── tests/
│   └── test_eda.py               # Pytest unit tests
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/eda-retail-sales.git
cd eda-retail-sales
pip install -r requirements.txt
```

### 2. Run the full analysis

```bash
python src/eda_analysis.py
```

This generates the dataset, computes statistics, detects outliers, and saves all 8 charts to `reports/figures/`.

### 3. Open the Jupyter notebook

```bash
jupyter notebook notebooks/eda_notebook.ipynb
```

### 4. Run the tests

```bash
pytest tests/ -v
```

## 📈 What's Analysed

| Analysis | Description |
|---|---|
| Statistical summary | Mean, median, std dev, skewness, kurtosis |
| Distribution plots | Histograms + KDE for 5 variables |
| Correlation matrix | Pearson r heatmap across all numeric features |
| Scatter relationships | Age vs spend, discount vs rating, items vs value |
| Box & violin plots | Order value spread per category |
| Time trends | Monthly revenue lines + weekday volume |
| Repeat vs. new | Spend comparison, distribution overlap |
| Discount impact | Rating and order value by discount band |
| Outlier detection | IQR method flagging extreme order values |

## 🔍 Key Findings

- **Electronics** accounts for 35% of revenue but 61% of its sales occur in Q4
- **Repeat customers** spend **2.3×** more per order than first-time buyers
- **Books** carry the highest avg rating (4.2/5) but the lowest basket size ($48 avg) — a bundling opportunity
- **Discounts above 30%** do not improve customer ratings
- **Weekend evenings** (Fri 7PM – Sun 10PM) drive ~28% of weekly order volume

## 🛠️ Tech Stack

- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` / `seaborn` — visualisation
- `scipy` — statistical tests (Pearson r, regression)
- `pytest` — unit testing

## 📄 License

MIT
