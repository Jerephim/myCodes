#!/usr/bin/env python3
"""
CSE 450 - Height → Shoe Size Predictor (simple, not fancy)

What this does:
1) Loads shoe-size-samples.csv (put it next to this script).
2) Cleans obvious issues (missing values, outliers).
3) Trains a tiny model to predict EU shoe size using height (cm) and sex.
4) Lets you enter your height/sex and gives a predicted EU shoe size.
5) (Optional) Enter your real shoe size to see prediction error.
6) Saves a quick scatter plot: height_vs_shoe.png

Run:
    python shoe_size_predictor.py
"""

import sys
import os
import math
import textwrap
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------
# Helpers
# ---------------------------

def find_column(candidates: List[str], df: pd.DataFrame) -> Optional[str]:
    """
    Try to find a column in df whose name contains ALL words in any of the provided candidate phrases.
    Example: candidates = ["height", "body height", "height_cm"]
    Returns the best match or None.
    """
    cols = list(df.columns)
    # Normalize
    def norm(s): return str(s).strip().lower().replace("-", " ").replace("_", " ")
    ncols = [norm(c) for c in cols]

    for cand in candidates:
        words = [w for w in norm(cand).split() if w]
        for i, nc in enumerate(ncols):
            if all(w in nc for w in words):
                return cols[i]
    return None


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to numeric if possible."""
    return pd.to_numeric(series, errors="coerce")


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Strip whitespace from headers
    df.columns = [c.strip() for c in df.columns]
    return df


def guess_columns(df: pd.DataFrame) -> Tuple[str, str, str]:
    """Guess the names of (height_cm, sex, eu_shoe) columns from common variants."""
    height_col = find_column(
        ["height", "height cm", "body height", "cm"], df
    )
    sex_col = find_column(
        ["sex", "gender", "biological sex"], df
    )
    shoe_col = find_column(
        ["shoe size", "shoe size eu", "eu shoe", "europe", "european shoe"], df
    )

    if height_col is None:
        raise ValueError("Couldn't find height column. Try renaming it to include the word 'height' or 'cm'.")
    if sex_col is None:
        raise ValueError("Couldn't find sex/gender column. Try renaming it to include 'sex' or 'gender'.")
    if shoe_col is None:
        raise ValueError("Couldn't find EU shoe size column. Try renaming to include 'shoe' and/or 'eu'.")

    return height_col, sex_col, shoe_col


def basic_clean(df: pd.DataFrame, height_col: str, sex_col: str, shoe_col: str) -> pd.DataFrame:
    # Coerce numeric
    df[height_col] = coerce_numeric(df[height_col])
    df[shoe_col] = coerce_numeric(df[shoe_col])

    # Normalize sex labels
    df[sex_col] = df[sex_col].astype(str).str.strip().str.lower()
    # Common normalizations
    repl = {
        "m": "male", "man": "male", "boy": "male",
        "f": "female", "woman": "female", "girl": "female"
    }
    df[sex_col] = df[sex_col].replace(repl)

    # Drop missing
    df = df.dropna(subset=[height_col, sex_col, shoe_col])

    # Remove obvious outliers (simple, not fancy)
    df = df[(df[height_col] >= 120) & (df[height_col] <= 220)]
    df = df[(df[shoe_col] >= 30) & (df[shoe_col] <= 52)]

    return df


def quick_eda(df: pd.DataFrame, height_col: str, sex_col: str, shoe_col: str) -> None:
    print("\n=== Quick EDA ===")
    print(f"Rows: {len(df):,}")
    print("\nHead:")
    print(df[[height_col, sex_col, shoe_col]].head())

    # Group stats
    print("\nBy sex (count / mean height / mean shoe):")
    grp = df.groupby(sex_col)[[height_col, shoe_col]].agg(['count', 'mean']).round(2)
    print(grp)

    # Correlation
    corr = df[[height_col, shoe_col]].corr().iloc[0,1]
    print(f"\nCorrelation between height and shoe size: {corr:.3f}")

    # Save a scatter (one plot, no styling)
    try:
        plt.figure()
        plt.scatter(df[height_col], df[shoe_col], s=10)  # no explicit colors
        plt.xlabel("Height (cm)")
        plt.ylabel("EU Shoe Size")
        plt.title("Height vs EU Shoe Size")
        plt.tight_layout()
        out_path = "height_vs_shoe.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"\nSaved scatter plot to: {out_path}")
    except Exception as e:
        print(f"Couldn't create plot: {e}")


def build_model(df: pd.DataFrame, height_col: str, sex_col: str, shoe_col: str):
    X = df[[height_col, sex_col]].copy()
    y = df[shoe_col].values

    # Column transformer: pass height as-is, one-hot encode sex
    numeric_features = [height_col]
    categorical_features = [sex_col]

    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("pre", pre),
        ("reg", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n=== Model Evaluation (Linear Regression) ===")
    print(f"Test MAE: {mae:.2f} EU sizes")
    print(f"Test R^2: {r2:.3f}")

    return model


# ---------------------------
# Conversions (approximate)
# ---------------------------

WOMENS_US_TO_EU = {
    4.0: 35.0, 4.5: 35.0, 5.0: 35.5, 5.5: 36.0, 6.0: 36.5, 6.5: 37.0,
    7.0: 37.5, 7.5: 38.0, 8.0: 38.5, 8.5: 39.0, 9.0: 39.5, 9.5: 40.0,
    10.0: 40.5, 10.5: 41.0, 11.0: 41.5, 11.5: 42.0, 12.0: 42.5
}

MENS_US_TO_EU = {
    6.0: 39.0, 6.5: 39.0, 7.0: 40.0, 7.5: 40.5, 8.0: 41.0, 8.5: 41.5,
    9.0: 42.0, 9.5: 42.5, 10.0: 43.0, 10.5: 43.5, 11.0: 44.0, 11.5: 44.5,
    12.0: 45.0, 13.0: 46.0, 14.0: 47.0, 15.0: 48.0, 16.0: 49.0
}

def approx_us_to_eu(us_size: float, sex: str) -> Optional[float]:
    s = str(sex).strip().lower()
    if s in ("female", "woman", "girl", "f"):
        table = WOMENS_US_TO_EU
    else:
        table = MENS_US_TO_EU
    # Pick nearest half-size present
    key = round(us_size * 2) / 2.0
    return table.get(key, None)


# ---------------------------
# Main
# ---------------------------

def main():
    print(textwrap.dedent("""
        CSE 450 — Height → Shoe Size (EU) Predictor
        -------------------------------------------
        Expected file: shoe-size-samples.csv  (place it next to this script)

        This script will:
          • load & clean the dataset
          • train a tiny linear model on height (cm) + sex
          • let you enter your height & sex to get a predicted EU shoe size
          • optionally compare with your real shoe size (US/EU accepted)

        Notes on bias/limits:
          • Data collected in a German class of part-time students/professionals.
          • Not representative of all ages/regions/body types.
          • Only height & sex used (very limited features).
          • Treat results as rough estimates, not sizing advice.
    """))

    csv_path = "shoe-size-samples.csv"
    if not os.path.exists(csv_path):
        print(f"ERROR: '{csv_path}' not found. Please put the dataset in the same folder.")
        sys.exit(1)

    df = load_dataset(csv_path)
    height_col, sex_col, shoe_col = guess_columns(df)
    df = basic_clean(df, height_col, sex_col, shoe_col)

    quick_eda(df, height_col, sex_col, shoe_col)
    model = build_model(df, height_col, sex_col, shoe_col)

    # Predict for the user
    print("\n=== Your Prediction ===")
    def ask_float(prompt):
        while True:
            try:
                return float(input(prompt).strip())
            except ValueError:
                print("Please enter a number.")

    def ask_sex(prompt):
        while True:
            s = input(prompt).strip().lower()
            if s in {"male", "m", "man", "boy", "female", "f", "woman", "girl"}:
                return "female" if s.startswith("f") or s in {"woman", "girl"} else "male"
            print("Type 'male' or 'female'.")

    your_height = ask_float("Enter your height in centimeters (e.g., 180): ")
    your_sex = ask_sex("Enter your sex ('male' or 'female'): ")

    X_new = pd.DataFrame({height_col: [your_height], sex_col: [your_sex]})
    pred_eu = float(model.predict(X_new)[0])
    print(f"\nPredicted EU shoe size: {pred_eu:.1f}")

    # Optional: compare with real size
    ans = input("\nDo you know your real shoe size? (y/n): ").strip().lower()
    if ans.startswith("y"):
        kind = input("Is your known size in US or EU? Type 'US' or 'EU': ").strip().lower()
        real_eu = None
        if kind == "eu":
            real_eu = ask_float("Enter your EU size (e.g., 43): ")
        else:
            real_us = ask_float("Enter your US size (e.g., 10.5): ")
            real_eu = approx_us_to_eu(real_us, your_sex)
            if real_eu is None:
                print("Couldn't convert your US size; skipping error calculation.")
        if real_eu is not None:
            err = abs(pred_eu - real_eu)
            print(f"Absolute error vs your EU size: {err:.1f}")
    print("\nDone. Good luck!")

if __name__ == "__main__":
    main()
