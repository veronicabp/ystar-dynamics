from pathlib import Path

import pandas as pd


def read_curve_workbooks(data_folder, subfolder):
    """Read the month-end spot curve from each workbook in a Bank of England archive."""
    folder = Path(data_folder) / "raw" / "boe" / subfolder
    workbooks = sorted(folder.glob("GLC * month end data_*.xlsx"))
    if not workbooks:
        raise FileNotFoundError(f"No Bank of England month-end workbooks in {folder}")
    frames = [pd.read_excel(path, sheet_name="4. spot curve", skiprows=3) for path in workbooks]
    return pd.concat(frames, ignore_index=True)


def clean_boe_data(df, tag=""):
    """
    Cleans the Bank of England interest rate data.
    Args:
        df (pd.DataFrame): DataFrame containing the raw interest rate data.
        tag (str): Suffix to append to the column names for differentiation.
    Returns:
        pd.DataFrame: A cleaned DataFrame with the date and interest rates.
    """
    df["date"] = pd.to_datetime(df["years:"], errors="coerce")
    df.rename(
        columns={col: f"uk{col}y{tag}" for col in df.columns if type(col) == int},
        inplace=True,
    )

    desired_years = [1, 5, 10, 25, 30]
    df = df[
        ["date"]
        + [f"uk{y}y{tag}" for y in desired_years if f"uk{y}y{tag}" in df.columns]
    ].copy()

    return df.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")


def get_boe_interest_rates(data_folder):
    """
    Reads and cleans Bank of England interest rate data, including nominal and real rates,
    and calculates forward rates for UK government bonds.
    Args:
        data_folder (str): Path to the folder containing the data files.
    """
    # ------------------------------------------------------------------------------
    # 1. Nominal interest rates
    # ------------------------------------------------------------------------------
    nominal_raw = read_curve_workbooks(data_folder, "glcnominalmonthedata")
    nominal_df = clean_boe_data(nominal_raw)

    # ------------------------------------------------------------------------------
    # 2. Real interest rates
    # ------------------------------------------------------------------------------
    real_raw = read_curve_workbooks(data_folder, "glcrealmonthedata")
    real_df = clean_boe_data(real_raw, tag="_real")
    merged = pd.merge(nominal_df, real_df, on="date", how="outer")  # or "inner"
    merged["year"] = merged["date"].dt.year
    merged["month"] = merged["date"].dt.month
    merged.dropna(subset=["year"], inplace=True)

    # ------------------------------------------------------------------------------
    # 4. Calculate forward rates
    # ------------------------------------------------------------------------------

    # Forward rates:
    merged["uk10y20"] = 100 * (
        ((1 + merged["uk30y"] / 100) ** 30 / (1 + merged["uk10y"] / 100) ** 10)
        ** (1 / 20)
        - 1
    )
    merged["uk10y15"] = 100 * (
        ((1 + merged["uk25y"] / 100) ** 25 / (1 + merged["uk10y"] / 100) ** 10)
        ** (1 / 15)
        - 1
    )
    merged["uk10y20_real"] = 100 * (
        (
            (1 + merged["uk30y_real"] / 100) ** 30
            / (1 + merged["uk10y_real"] / 100) ** 10
        )
        ** (1 / 20)
        - 1
    )
    merged["uk10y15_real"] = 100 * (
        (
            (1 + merged["uk25y_real"] / 100) ** 25
            / (1 + merged["uk10y_real"] / 100) ** 10
        )
        ** (1 / 15)
        - 1
    )

    merged.to_stata(
        Path(data_folder) / "clean" / "uk_interest_rates.dta", write_index=False
    )
