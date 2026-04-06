"""
Real Estate Market Analysis
============================
Author  : Raksha Gowda
GitHub  : github.com/rakshagowda291125-droid
LinkedIn: linkedin.com/in/raksha-05aaa7381

Performs end-to-end EDA on a housing dataset:
  - Data cleaning & preprocessing
  - Exploratory data analysis
  - Feature correlation & insights
  - Exports cleaned data + summary stats
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# ─── STYLE ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d0d14",
    "axes.facecolor":   "#13131e",
    "axes.edgecolor":   "#2a2a3a",
    "axes.labelcolor":  "#c9c6bb",
    "axes.titlecolor":  "#ede9de",
    "xtick.color":      "#6b6860",
    "ytick.color":      "#6b6860",
    "text.color":       "#ede9de",
    "grid.color":       "#1e1e2e",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "monospace",
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

GOLD   = "#c9a84c"
BLUE   = "#4c7ac9"
GREEN  = "#4cc988"
CORAL  = "#c94c4c"
PURPLE = "#9b59b6"
COLORS = [GOLD, BLUE, GREEN, CORAL, PURPLE]

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── 1. DATA GENERATION (synthetic but realistic) ─────────────────────────────
def generate_dataset(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic housing dataset."""
    np.random.seed(seed)
    locations = {
        "Whitefield":    {"base": 6500, "demand": 0.88},
        "Koramangala":   {"base": 9200, "demand": 0.95},
        "HSR Layout":    {"base": 7800, "demand": 0.91},
        "Electronic City":{"base": 5200, "demand": 0.75},
        "Indiranagar":   {"base": 10500,"demand": 0.97},
        "Marathahalli":  {"base": 5800, "demand": 0.72},
        "Hebbal":        {"base": 7100, "demand": 0.83},
        "Sarjapur":      {"base": 5500, "demand": 0.70},
    }
    loc_names   = list(locations.keys())
    loc_weights = [0.15, 0.12, 0.14, 0.10, 0.10, 0.13, 0.13, 0.13]
    chosen_locs = np.random.choice(loc_names, n, p=loc_weights)

    sqft        = np.random.normal(1200, 450, n).clip(350, 4000).round(-1)
    bedrooms    = np.random.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.35, 0.35, 0.15, 0.05])
    bathrooms   = np.clip(bedrooms - np.random.choice([0, 1], n, p=[0.7, 0.3]), 1, 5)
    age_years   = np.random.exponential(8, n).clip(0, 40).round(1)
    floor       = np.random.randint(0, 25, n)
    parking     = np.random.choice([0, 1, 2], n, p=[0.15, 0.60, 0.25])
    furnished   = np.random.choice(["Unfurnished", "Semi-Furnished", "Furnished"],
                                    n, p=[0.30, 0.45, 0.25])

    prices = []
    for i, loc in enumerate(chosen_locs):
        base        = locations[loc]["base"]
        demand      = locations[loc]["demand"]
        price_sqft  = base * demand
        price_sqft += sqft[i]   * 0.5
        price_sqft += bedrooms[i] * 150
        price_sqft -= age_years[i] * 30
        price_sqft += floor[i]  * 20
        price_sqft += parking[i] * 100
        if furnished[i] == "Furnished":     price_sqft += 500
        elif furnished[i] == "Semi-Furnished": price_sqft += 200
        noise = np.random.normal(0, price_sqft * 0.08)
        prices.append(max(price_sqft + noise, 2000))

    df = pd.DataFrame({
        "location":   chosen_locs,
        "sqft":       sqft.astype(int),
        "bedrooms":   bedrooms,
        "bathrooms":  bathrooms.astype(int),
        "age_years":  age_years,
        "floor":      floor,
        "parking":    parking,
        "furnished":  furnished,
        "price_sqft": [round(p, 2) for p in prices],
    })
    df["total_price"] = (df["sqft"] * df["price_sqft"] / 100000).round(2)  # in Lakhs

    # Inject ~5% dirt: nulls & outliers for realistic cleaning demo
    null_idx = np.random.choice(df.index, int(n * 0.04), replace=False)
    df.loc[null_idx[:len(null_idx)//2], "age_years"]  = np.nan
    df.loc[null_idx[len(null_idx)//2:], "price_sqft"] = np.nan
    out_idx = np.random.choice(df.index, 5, replace=False)
    df.loc[out_idx, "price_sqft"] = df["price_sqft"].mean() * np.random.uniform(3, 5, 5)

    return df


# ─── 2. CLEANING ──────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the dataset and return cleaned df + report."""
    report = {
        "original_rows": len(df),
        "nulls_before":  int(df.isnull().sum().sum()),
        "duplicates":    int(df.duplicated().sum()),
    }

    df = df.drop_duplicates()
    df["age_years"] = df["age_years"].fillna(df["age_years"].median())

    # Remove price outliers (IQR method)
    Q1, Q3 = df["price_sqft"].quantile(0.25), df["price_sqft"].quantile(0.75)
    IQR     = Q3 - Q1
    before  = len(df)
    df      = df[df["price_sqft"].between(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)]
    report["outliers_removed"] = before - len(df)

    df["price_sqft"] = df["price_sqft"].fillna(df.groupby("location")["price_sqft"].transform("median"))
    df["total_price"] = (df["sqft"] * df["price_sqft"] / 100000).round(2)

    report["nulls_after"]  = int(df.isnull().sum().sum())
    report["cleaned_rows"] = len(df)

    return df.reset_index(drop=True), report


# ─── 3. EDA PLOTS ─────────────────────────────────────────────────────────────
def plot_price_by_location(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 6))
    order = df.groupby("location")["price_sqft"].median().sort_values(ascending=False).index
    medians = df.groupby("location")["price_sqft"].median().loc[order]

    bars = ax.barh(order, medians, color=GOLD, alpha=0.85, height=0.6)
    for bar, val in zip(bars, medians):
        ax.text(val + 100, bar.get_y() + bar.get_height() / 2,
                f"₹{val:,.0f}", va="center", fontsize=10, color=GOLD)

    ax.set_xlabel("Median Price per Sq.ft (₹)", fontsize=11)
    ax.set_title("Median Price per Sq.ft by Location", fontsize=14, pad=16, color="#ede9de", fontweight="bold")
    ax.axvline(medians.mean(), color=BLUE, linestyle="--", linewidth=1.2, label=f"Overall median: ₹{medians.mean():,.0f}")
    ax.legend(fontsize=9, facecolor="#13131e", edgecolor="#2a2a3a")
    ax.grid(axis="x")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/01_price_by_location.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("  ✓ Saved 01_price_by_location.png")


def plot_price_vs_sqft(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(df["sqft"], df["price_sqft"],
                         c=df["bedrooms"], cmap="YlOrBr",
                         alpha=0.6, s=30, edgecolors="none")
    m, b = np.polyfit(df["sqft"], df["price_sqft"], 1)
    x_line = np.linspace(df["sqft"].min(), df["sqft"].max(), 200)
    ax.plot(x_line, m * x_line + b, color=GOLD, linewidth=2, label=f"Trend (slope={m:.2f})")

    cb = plt.colorbar(scatter, ax=ax)
    cb.set_label("Bedrooms", color="#c9c6bb")
    cb.ax.yaxis.set_tick_params(color="#c9c6bb")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#c9c6bb")

    ax.set_xlabel("Size (sq.ft)", fontsize=11)
    ax.set_ylabel("Price per Sq.ft (₹)", fontsize=11)
    ax.set_title("Price vs Size — Colored by Bedrooms", fontsize=14, pad=16, fontweight="bold")
    ax.legend(fontsize=9, facecolor="#13131e", edgecolor="#2a2a3a")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/02_price_vs_sqft.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("  ✓ Saved 02_price_vs_sqft.png")


def plot_price_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(df["total_price"], bins=40, color=GOLD, alpha=0.8, edgecolor="#0d0d14")
    axes[0].axvline(df["total_price"].median(), color=BLUE, linestyle="--", linewidth=1.5,
                    label=f"Median: ₹{df['total_price'].median():.1f}L")
    axes[0].axvline(df["total_price"].mean(), color=CORAL, linestyle="--", linewidth=1.5,
                    label=f"Mean: ₹{df['total_price'].mean():.1f}L")
    axes[0].set_xlabel("Total Price (Lakhs ₹)", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].set_title("Price Distribution", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=9, facecolor="#13131e", edgecolor="#2a2a3a")
    axes[0].grid(True)

    furnished_medians = df.groupby("furnished")["price_sqft"].median().sort_values()
    colors_furn = [BLUE, GOLD, GREEN]
    axes[1].bar(furnished_medians.index, furnished_medians.values,
                color=colors_furn, alpha=0.85, width=0.5)
    for i, (cat, val) in enumerate(furnished_medians.items()):
        axes[1].text(i, val + 50, f"₹{val:,.0f}", ha="center", fontsize=10, color="#ede9de")
    axes[1].set_ylabel("Median Price per Sq.ft (₹)", fontsize=11)
    axes[1].set_title("Price by Furnishing Status", fontsize=13, fontweight="bold")
    axes[1].grid(axis="y")

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/03_distributions.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("  ✓ Saved 03_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    num_cols = ["sqft", "bedrooms", "bathrooms", "age_years", "floor", "parking", "price_sqft", "total_price"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                annot=True, fmt=".2f", square=True, linewidths=0.5,
                linecolor="#0d0d14", ax=ax,
                annot_kws={"size": 9, "color": "#ede9de"},
                cbar_kws={"shrink": 0.8})

    ax.set_title("Feature Correlation Matrix", fontsize=14, pad=16, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/04_correlation.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("  ✓ Saved 04_correlation.png")


def plot_demand_index(df: pd.DataFrame):
    demand = df.groupby("location").agg(
        avg_price=("price_sqft", "mean"),
        listing_count=("price_sqft", "count")
    ).reset_index()
    demand["demand_index"] = (
        (demand["avg_price"] / demand["avg_price"].max()) * 0.6 +
        (demand["listing_count"] / demand["listing_count"].max()) * 0.4
    ).round(3)
    demand = demand.sort_values("demand_index", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(demand["location"], demand["demand_index"],
                  color=[GOLD if d >= 0.85 else BLUE if d >= 0.65 else "#555" for d in demand["demand_index"]],
                  alpha=0.88, width=0.6)

    for bar, val in zip(bars, demand["demand_index"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=10)

    ax.axhline(0.75, color=CORAL, linestyle="--", linewidth=1.2, label="High demand threshold (0.75)")
    patches = [mpatches.Patch(color=GOLD, label="High demand"),
               mpatches.Patch(color=BLUE, label="Moderate demand"),
               mpatches.Patch(color="#555", label="Low demand")]
    ax.legend(handles=patches, fontsize=9, facecolor="#13131e", edgecolor="#2a2a3a")

    ax.set_ylabel("Demand Index (0–1)", fontsize=11)
    ax.set_title("Market Demand Index by Location", fontsize=14, pad=16, fontweight="bold")
    ax.set_xticklabels(demand["location"], rotation=30, ha="right", fontsize=9)
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/05_demand_index.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("  ✓ Saved 05_demand_index.png")


# ─── 4. INSIGHTS ──────────────────────────────────────────────────────────────
def print_insights(df: pd.DataFrame, report: dict):
    print("\n" + "=" * 58)
    print("  REAL ESTATE MARKET ANALYSIS — KEY INSIGHTS")
    print("=" * 58)

    print(f"\n📋 DATA QUALITY REPORT")
    print(f"   Original rows   : {report['original_rows']}")
    print(f"   Nulls resolved  : {report['nulls_before']}")
    print(f"   Outliers removed: {report['outliers_removed']}")
    print(f"   Duplicates found: {report['duplicates']}")
    print(f"   Clean dataset   : {report['cleaned_rows']} rows")

    print(f"\n💰 PRICE INSIGHTS")
    print(f"   Avg. price/sqft : ₹{df['price_sqft'].mean():,.0f}")
    print(f"   Median total    : ₹{df['total_price'].median():.1f} Lakhs")
    print(f"   Highest area    : {df.groupby('location')['price_sqft'].mean().idxmax()}")
    print(f"   Most affordable : {df.groupby('location')['price_sqft'].mean().idxmin()}")

    corr = df[["sqft", "bedrooms", "age_years", "floor", "price_sqft"]].corr()["price_sqft"].drop("price_sqft")
    top2 = corr.abs().nlargest(2)
    print(f"\n📊 TOP PRICE DRIVERS")
    for feat, val in top2.items():
        direction = "positive" if corr[feat] > 0 else "negative"
        print(f"   {feat:<15}: r = {corr[feat]:+.3f} ({direction})")

    print(f"\n🏠 FURNISHED PREMIUM")
    furnished_grp = df.groupby("furnished")["price_sqft"].mean().sort_values()
    base_price = furnished_grp.iloc[0]
    for cat, price in furnished_grp.items():
        premium = ((price - base_price) / base_price * 100)
        print(f"   {cat:<20}: ₹{price:,.0f}/sqft  (+{premium:.1f}% vs unfurnished)")

    print(f"\n📈 BEDROOM BREAKDOWN")
    bed_grp = df.groupby("bedrooms").agg(count=("price_sqft","count"), avg=("price_sqft","mean"))
    for bhk, row in bed_grp.iterrows():
        print(f"   {bhk} BHK  | {int(row['count']):>3} listings | ₹{row['avg']:,.0f}/sqft")

    print("\n" + "=" * 58)
    print("  ✅ All plots saved to ./outputs/")
    print("=" * 58 + "\n")


# ─── 5. EXPORT ────────────────────────────────────────────────────────────────
def export_data(df: pd.DataFrame):
    df.to_csv(f"{OUTPUT_DIR}/cleaned_data.csv", index=False)
    summary = df.describe().round(2)
    summary.to_csv(f"{OUTPUT_DIR}/summary_stats.csv")
    print(f"\n  ✓ Exported cleaned_data.csv ({len(df)} rows)")
    print(f"  ✓ Exported summary_stats.csv")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n⚡ Real Estate Market Analysis — Starting...\n")

    print("  [1/5] Generating dataset...")
    raw_df = generate_dataset(n=500)

    print("  [2/5] Cleaning data...")
    df, report = clean_data(raw_df)

    print("  [3/5] Generating visualizations...")
    plot_price_by_location(df)
    plot_price_vs_sqft(df)
    plot_price_distribution(df)
    plot_correlation_heatmap(df)
    plot_demand_index(df)

    print("  [4/5] Printing insights...")
    print_insights(df, report)

    print("  [5/5] Exporting data...")
    export_data(df)

    print("\n🎉 Analysis complete! Open ./outputs/ to view results.\n")
