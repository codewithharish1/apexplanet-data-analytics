"""Data cleaning pipeline for the Superstore Sales dataset."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "superstore_cleaned.csv"

CATEGORICAL_COLUMNS = [
    "Ship Mode",
    "Segment",
    "Country",
    "City",
    "State",
    "Region",
    "Category",
    "Sub-Category",
]

DATE_COLUMNS = ["Order Date", "Ship Date"]

# Known US ZIP code for Burlington, Vermont (missing in raw Superstore dataset).
KNOWN_CITY_STATE_POSTAL = {
    ("Burlington", "Vermont"): "05401",
}


def load_data(filepath: Path) -> pd.DataFrame:
    """Load raw CSV data into a pandas DataFrame."""
    return pd.read_csv(filepath)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Postal Code values using known city/state or group mode."""
    cleaned = df.copy()

    # Format non-null numeric postal codes as zero-padded 5-digit strings first.
    postal = cleaned["Postal Code"]
    cleaned["Postal Code"] = postal.apply(
        lambda val: f"{int(val):05d}" if pd.notna(val) else pd.NA
    )

    for (city, state), code in KNOWN_CITY_STATE_POSTAL.items():
        mask = (
            cleaned["Postal Code"].isna()
            & (cleaned["City"] == city)
            & (cleaned["State"] == state)
        )
        cleaned.loc[mask, "Postal Code"] = code

    # Fallback: fill any remaining missing postal codes by State mode, then "00000".
    if cleaned["Postal Code"].isna().any():
        state_modes = cleaned.groupby("State")["Postal Code"].transform(
            lambda s: s.mode().iloc[0] if not s.mode().empty else "00000"
        )
        cleaned["Postal Code"] = cleaned["Postal Code"].fillna(state_modes)

    # Drop any row still missing critical order/sales identifiers.
    cleaned = cleaned.dropna(subset=["Order ID", "Order Date", "Sales"])
    return cleaned


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove duplicate records, ignoring surrogate Row ID."""
    dedupe_cols = [col for col in df.columns if col != "Row ID"]
    before = len(df)
    cleaned = df.drop_duplicates(subset=dedupe_cols, keep="first").reset_index(drop=True)
    removed = before - len(cleaned)
    return cleaned, removed


def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date columns (dd/mm/yyyy), trim strings, and cast categories."""
    cleaned = df.copy()

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].str.strip()

    for col in DATE_COLUMNS:
        cleaned[col] = pd.to_datetime(cleaned[col], format="%d/%m/%Y")

    for col in CATEGORICAL_COLUMNS:
        cleaned[col] = cleaned[col].astype("category")

    cleaned["Postal Code"] = cleaned["Postal Code"].astype("string")
    cleaned["Sales"] = pd.to_numeric(cleaned["Sales"], errors="coerce")
    return cleaned


def handle_outliers_iqr(
    df: pd.DataFrame, column: str = "Sales"
) -> tuple[pd.DataFrame, dict]:
    """Detect and cap outliers using the 1.5 * IQR rule while preserving raw values."""
    cleaned = df.copy()

    q1 = float(cleaned[column].quantile(0.25))
    q3 = float(cleaned[column].quantile(0.75))
    iqr = q3 - q1
    lower_bound = max(0.0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (cleaned[column] < lower_bound) | (cleaned[column] > upper_bound)

    cleaned[f"{column}_Original"] = cleaned[column]
    cleaned[f"Is_{column}_Outlier"] = outlier_mask
    cleaned[column] = cleaned[column].clip(lower=lower_bound, upper=upper_bound)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "outliers_capped": int(outlier_mask.sum()),
    }
    return cleaned, stats


def save_cleaned_data(df: pd.DataFrame, output_path: Path) -> None:
    """Save the cleaned DataFrame to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    raw_df = load_data(RAW_DATA_PATH)
    print(f"Loaded raw dataset: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
    print(f"Missing values before cleaning:\n{raw_df.isna().sum()[raw_df.isna().sum() > 0]}")

    df_no_missing = handle_missing_values(raw_df)
    df_deduped, removed_dupes = remove_duplicates(df_no_missing)
    df_typed = fix_data_types(df_deduped)
    df_cleaned, iqr_stats = handle_outliers_iqr(df_typed, column="Sales")

    save_cleaned_data(df_cleaned, CLEANED_DATA_PATH)

    print(f"\nRemoved duplicate rows (excluding Row ID): {removed_dupes}")
    print(f"Missing values after cleaning: {int(df_cleaned.isna().sum().sum())}")
    print(
        "IQR Sales bounds: "
        f"Q1={iqr_stats['q1']:.2f}, Q3={iqr_stats['q3']:.2f}, "
        f"IQR={iqr_stats['iqr']:.2f}, "
        f"Bounds=[{iqr_stats['lower_bound']:.2f}, {iqr_stats['upper_bound']:.2f}], "
        f"Outliers capped={iqr_stats['outliers_capped']}"
    )
    print("\nData types after cleaning:")
    print(df_cleaned.dtypes)
    print(
        f"\nSaved cleaned dataset to {CLEANED_DATA_PATH} "
        f"({df_cleaned.shape[0]} rows, {df_cleaned.shape[1]} columns)"
    )


if __name__ == "__main__":
    main()
