"""
Exploratory Data Analysis (EDA) - Retail Sales Dataset
=======================================================
Uncovers patterns, trends, correlations, and outliers
in a synthetic retail transactions dataset.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
import os

warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
os.makedirs("reports/figures", exist_ok=True)

# ── Seaborn theme ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
PALETTE = ["#3266AD", "#1D9E75", "#BA7517", "#993556", "#534AB7"]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_dataset(n: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic retail sales dataset."""
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Clothing", "Home & Garden", "Books", "Sports"]
    cat_weights = [0.35, 0.23, 0.19, 0.10, 0.13]

    cat = rng.choice(categories, size=n, p=cat_weights)

    # Base order value varies by category
    base_price = {
        "Electronics": 280, "Clothing": 130,
        "Home & Garden": 175, "Books": 45, "Sports": 190
    }
    order_value = np.array([
        max(12, rng.lognormal(np.log(base_price[c]), 0.55))
        for c in cat
    ]).round(2)

    age = rng.normal(38, 12, n).clip(18, 72).astype(int)
    items = rng.choice(range(1, 13), n, p=[0.18,0.22,0.20,0.15,0.10,0.06,0.04,0.02,0.01,0.01,0.005,0.005])
    discount = rng.choice([0,5,10,15,20,25,30,40,50], n,
                          p=[0.28,0.10,0.15,0.18,0.12,0.08,0.05,0.03,0.01])
    rating = np.clip(rng.normal(3.8, 0.9, n), 1, 5).round(1)

    dates = pd.date_range("2023-01-01", "2023-12-31", periods=n)
    dates = pd.to_datetime(rng.choice(dates, n, replace=False))

    df = pd.DataFrame({
        "date": dates,
        "category": cat,
        "order_value": order_value,
        "customer_age": age,
        "items_per_order": items,
        "discount_pct": discount,
        "rating": rating,
        "month": dates.month,
        "weekday": dates.day_of_week,
        "hour": rng.integers(0, 24, n),
    })

    # Repeat customer flag (correlated with higher spend)
    df["repeat_customer"] = rng.random(n) < 0.64
    df.loc[df["repeat_customer"], "order_value"] *= rng.uniform(1.8, 2.8,
        df["repeat_customer"].sum())
    df["order_value"] = df["order_value"].round(2)

    return df.sort_values("date").reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return extended descriptive statistics including skew and kurtosis."""
    numeric = df.select_dtypes(include=np.number).drop(columns=["month","weekday","hour"])
    desc = numeric.describe().T
    desc["skewness"] = numeric.skew()
    desc["kurtosis"] = numeric.kurtosis()
    desc["missing"] = numeric.isnull().sum()
    desc["missing_%"] = (desc["missing"] / len(df) * 100).round(2)
    return desc.round(3)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_overview(df: pd.DataFrame):
    """Revenue share and category summary."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Revenue Overview by Category", fontsize=14, fontweight="bold", y=1.01)

    rev = df.groupby("category")["order_value"].sum().sort_values(ascending=False)

    # Bar chart
    bars = axes[0].bar(rev.index, rev.values / 1e6, color=PALETTE, edgecolor="white", linewidth=0.5)
    axes[0].set_title("Total Revenue (USD millions)")
    axes[0].set_ylabel("Revenue ($M)")
    axes[0].set_xlabel("")
    for bar, val in zip(bars, rev.values / 1e6):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"${val:.2f}M", ha="center", va="bottom", fontsize=9)

    # Donut
    wedges, texts, autotexts = axes[1].pie(
        rev.values, labels=rev.index, colors=PALETTE,
        autopct="%1.1f%%", startangle=140,
        wedgeprops=dict(width=0.55, edgecolor="white")
    )
    axes[1].set_title("Revenue Share (%)")

    plt.tight_layout()
    plt.savefig("reports/figures/01_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 01_overview.png")


def plot_distributions(df: pd.DataFrame):
    """Histograms + KDE for key numeric variables."""
    cols = ["order_value", "customer_age", "items_per_order", "discount_pct", "rating"]
    labels = ["Order Value ($)", "Customer Age", "Items per Order", "Discount (%)", "Rating (1-5)"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Variable Distributions", fontsize=14, fontweight="bold")
    axes_flat = axes.flatten()

    for i, (col, lbl) in enumerate(zip(cols, labels)):
        ax = axes_flat[i]
        sns.histplot(df[col], kde=True, ax=ax, color=PALETTE[i % len(PALETTE)], bins=25, alpha=0.7)
        ax.set_title(lbl)
        ax.set_xlabel("")
        skew = df[col].skew()
        ax.annotate(f"skew = {skew:.2f}", xy=(0.97, 0.93), xycoords="axes fraction",
                    ha="right", fontsize=8, color="gray")

    axes_flat[-1].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/figures/02_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 02_distributions.png")


def plot_correlation_matrix(df: pd.DataFrame):
    """Pearson correlation heatmap."""
    numeric = df.select_dtypes(include=np.number).drop(columns=["month","weekday","hour"])
    corr = numeric.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Pearson Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig("reports/figures/03_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 03_correlation_matrix.png")


def plot_scatter_pairs(df: pd.DataFrame):
    """Key scatter relationships with regression lines."""
    pairs = [
        ("customer_age",   "order_value",  "Customer Age", "Order Value ($)"),
        ("discount_pct",   "rating",       "Discount (%)", "Rating"),
        ("items_per_order","order_value",  "Items per Order", "Order Value ($)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Key Scatter Relationships", fontsize=14, fontweight="bold")

    for ax, (x, y, xl, yl) in zip(axes, pairs):
        sample = df.sample(min(600, len(df)), random_state=1)
        ax.scatter(sample[x], sample[y], alpha=0.35, s=18, color=PALETTE[0])
        # Regression line
        m, b, r, p, _ = stats.linregress(df[x], df[y])
        xr = np.linspace(df[x].min(), df[x].max(), 100)
        ax.plot(xr, m * xr + b, color=PALETTE[2], linewidth=1.8, label=f"r = {r:.2f}")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("reports/figures/04_scatter_pairs.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 04_scatter_pairs.png")


def plot_boxplots(df: pd.DataFrame):
    """Order value distribution per category."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Order Value by Category", fontsize=14, fontweight="bold")

    order = df.groupby("category")["order_value"].median().sort_values(ascending=False).index.tolist()

    sns.boxplot(data=df, x="category", y="order_value", order=order,
                palette=PALETTE, ax=axes[0], fliersize=3)
    axes[0].set_title("Box Plot (with outliers)")
    axes[0].set_xlabel(""); axes[0].set_ylabel("Order Value ($)")

    sns.violinplot(data=df, x="category", y="order_value", order=order,
                   palette=PALETTE, ax=axes[1], inner="quartile", cut=0)
    axes[1].set_title("Violin Plot")
    axes[1].set_xlabel(""); axes[1].set_ylabel("")

    plt.tight_layout()
    plt.savefig("reports/figures/05_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 05_boxplots.png")


def plot_time_trends(df: pd.DataFrame):
    """Monthly revenue trends per top-3 category."""
    top3 = ["Electronics", "Clothing", "Home & Garden"]
    monthly = (df[df["category"].isin(top3)]
               .groupby(["month", "category"])["order_value"]
               .sum()
               .reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Temporal Trends", fontsize=14, fontweight="bold")

    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    for i, cat in enumerate(top3):
        data = monthly[monthly["category"] == cat].sort_values("month")
        axes[0].plot(data["month"], data["order_value"] / 1000,
                     marker="o", markersize=4, label=cat,
                     color=PALETTE[i], linewidth=2)
    axes[0].set_title("Monthly Revenue by Category")
    axes[0].set_xticks(range(1, 13)); axes[0].set_xticklabels(months, rotation=45)
    axes[0].set_ylabel("Revenue ($K)"); axes[0].legend()

    # Weekday volume
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    vol = df.groupby("weekday").size().reindex(range(7))
    colors = [PALETTE[4] if d >= 5 else PALETTE[0] for d in range(7)]
    axes[1].bar(days, vol.values, color=colors, edgecolor="white")
    axes[1].set_title("Order Volume by Weekday")
    axes[1].set_ylabel("Number of Orders")

    plt.tight_layout()
    plt.savefig("reports/figures/06_time_trends.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 06_time_trends.png")


def plot_repeat_vs_new(df: pd.DataFrame):
    """Compare repeat vs. new customer spend."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Repeat vs. New Customers", fontsize=14, fontweight="bold")

    label_map = {True: "Repeat", False: "New"}
    df["customer_type"] = df["repeat_customer"].map(label_map)

    sns.histplot(data=df, x="order_value", hue="customer_type",
                 bins=30, kde=True, palette=[PALETTE[0], PALETTE[2]],
                 ax=axes[0], alpha=0.6)
    axes[0].set_title("Order Value Distribution")
    axes[0].set_xlabel("Order Value ($)")

    avg = df.groupby("customer_type")["order_value"].mean()
    bars = axes[1].bar(avg.index, avg.values, color=[PALETTE[0], PALETTE[2]],
                       edgecolor="white", width=0.5)
    for bar, val in zip(bars, avg.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                     f"${val:.0f}", ha="center", fontsize=10, fontweight="bold")
    axes[1].set_title("Avg Order Value")
    axes[1].set_ylabel("USD")

    plt.tight_layout()
    plt.savefig("reports/figures/07_repeat_vs_new.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 07_repeat_vs_new.png")


def plot_discount_impact(df: pd.DataFrame):
    """Does discounting help ratings and revenue?"""
    df["discount_bin"] = pd.cut(df["discount_pct"],
        bins=[-1, 0, 10, 20, 30, 50], labels=["None","1-10%","11-20%","21-30%","31-50%"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Impact of Discounts", fontsize=14, fontweight="bold")

    avg_rating = df.groupby("discount_bin", observed=True)["rating"].mean()
    axes[0].bar(avg_rating.index, avg_rating.values, color=PALETTE, edgecolor="white")
    axes[0].set_ylim(3.0, 4.5)
    axes[0].set_title("Avg Rating by Discount Band")
    axes[0].set_ylabel("Rating (1-5)")

    avg_val = df.groupby("discount_bin", observed=True)["order_value"].mean()
    axes[1].bar(avg_val.index, avg_val.values, color=PALETTE, edgecolor="white")
    axes[1].set_title("Avg Order Value by Discount Band")
    axes[1].set_ylabel("Order Value ($)")

    plt.tight_layout()
    plt.savefig("reports/figures/08_discount_impact.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Saved 08_discount_impact.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. OUTLIER DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Flag outliers using IQR method."""
    col = "order_value"
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = df[(df[col] < lo) | (df[col] > hi)][["date","category","order_value","customer_age"]]
    return outliers.sort_values("order_value", ascending=False).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MAIN RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 55)
    print("  EXPLORATORY DATA ANALYSIS — RETAIL SALES DATASET")
    print("═" * 55)

    print("\n[1/5] Generating dataset …")
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/retail_sales.csv", index=False)
    print(f"      {len(df):,} rows × {df.shape[1]} columns saved to data/retail_sales.csv")

    print("\n[2/5] Statistical summary")
    summary = statistical_summary(df)
    print(summary.to_string())
    summary.to_csv("reports/statistical_summary.csv")

    print("\n[3/5] Outlier detection")
    outliers = detect_outliers(df)
    print(f"      {len(outliers)} outliers detected (IQR method)")
    outliers.to_csv("reports/outliers.csv", index=False)

    print("\n[4/5] Generating visualisations …")
    plot_overview(df)
    plot_distributions(df)
    plot_correlation_matrix(df)
    plot_scatter_pairs(df)
    plot_boxplots(df)
    plot_time_trends(df)
    plot_repeat_vs_new(df)
    plot_discount_impact(df)

    print("\n[5/5] Key findings")
    repeat_avg = df[df["repeat_customer"]]["order_value"].mean()
    new_avg    = df[~df["repeat_customer"]]["order_value"].mean()
    top_cat    = df.groupby("category")["order_value"].sum().idxmax()
    best_rated = df.groupby("category")["rating"].mean().idxmax()
    peak_month = df.groupby("month")["order_value"].sum().idxmax()

    findings = {
        "Top revenue category"    : top_cat,
        "Highest rated category"  : best_rated,
        "Peak revenue month"      : pd.Timestamp(f"2023-{peak_month:02d}-01").strftime("%B"),
        "Repeat customer avg ($)" : f"{repeat_avg:.0f}",
        "New customer avg ($)"    : f"{new_avg:.0f}",
        "Repeat vs new multiplier": f"{repeat_avg / new_avg:.1f}×",
    }
    for k, v in findings.items():
        print(f"      {k:<35} {v}")

    print("\n" + "─" * 55)
    print("  All outputs saved to reports/ and data/")
    print("─" * 55 + "\n")


if __name__ == "__main__":
    main()
