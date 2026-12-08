# apexplanet-data-analytics

Data Analytics internship project analyzing the **Superstore Sales** dataset (`rohitsahoo/sales-forecasting`).

## Project Structure

```text
apexplanet-data-analytics/
├── data/
│   ├── train.csv                  # Raw Kaggle Superstore Sales dataset (9,800 rows)
│   └── superstore_cleaned.csv     # Cleaned dataset (9,799 rows, IQR outlier handling)
├── notebooks/
│   └── 01_eda_superstore.ipynb    # Executed EDA notebook with charts & 5 key insights
├── scripts/
│   └── data_cleaning.py           # Reproducible pandas data cleaning pipeline
├── reports/
│   └── figures/                   # Exported EDA visualizations (PNG)
├── dashboards/
├── requirements.txt
└── README.md
```

## Completed Steps

### 1. Environment & Dataset Setup
- Installed core analytics libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `plotly`, `sqlalchemy`) in `.venv`.
- Downloaded the Superstore Sales dataset (`data/train.csv`: 9,800 rows × 18 columns).

### 2. Data Cleaning (`scripts/data_cleaning.py` → `data/superstore_cleaned.csv`)
- **Missing values:** Filled 11 missing `Postal Code` entries (Burlington, Vermont) with `05401` and formatted postal codes as zero-padded 5-digit strings (`0` remaining nulls).
- **Duplicates:** Removed 1 duplicate line item (ignoring surrogate `Row ID`), leaving 9,799 rows.
- **Data types:** Parsed `Order Date` and `Ship Date` (`dd/mm/yyyy`) to `datetime64`, trimmed strings, and cast categorical columns (`Ship Mode`, `Segment`, `Country`, `City`, `State`, `Region`, `Category`, `Sub-Category`) to `category`.
- **Outliers (IQR method on `Sales`):** Computed `Q1 = 17.25`, `Q3 = 210.57`, `IQR = 193.32` (bounds `[0.00, 500.56]`); capped 1,145 high-value outliers in `Sales` while preserving `Sales_Original` and `Is_Sales_Outlier`.

### 3. Exploratory Data Analysis (`notebooks/01_eda_superstore.ipynb`)
- Generated full `info()` and `describe()` summaries across numeric and categorical features.
- Created distribution plots (histograms & boxplots), categorical bar charts (Category, Region, Segment, Top 10 Sub-Categories), a correlation matrix heatmap, and time-series line charts (2015–2018 monthly trends & seasonality).
- Saved charts to `reports/figures/` and documented **5 key insights**:
  1. **Severe Right-Skew:** Raw sales range from `$0.44` to `$22,638.48` (mean `$230.79` vs. median `$54.46`); the 1,145 outlier items (`11.7%`) contribute ~39.0% of gross revenue (`$2,261,255.41` raw vs. `$1,379,618.91` IQR-capped).
  2. **Category Revenue vs. Volume:** Technology leads revenue (`$827,455.87`, `36.6%`) with 1,813 items, while Office Supplies leads volume (5,909 items, `60.3%`); Phones (`$327,782.45`) and Chairs (`$322,541.36`) are the top sub-categories.
  3. **Regional & Segment Concentration:** West (`31.4%`) and East (`29.6%`) generate `61.0%` of revenue; Consumer represents `50.8%` across segments.
  4. **Growth & Q4 Seasonality:** Annual revenue grew `+50.6%` from 2015 (`$479,574.84`) to 2018 (`$722,052.02`), with recurring peaks in September–December (November peak `$350,161.71`, February low `$59,371.12`).
  5. **Non-Linear Drivers:** Near-zero linear correlation between `Sales_Original` and `Shipping_Days` (`r = -0.01`) or `Order_Month` (`r = 0.00`), showing revenue is driven by Q4 seasonality and product/segment mix.
