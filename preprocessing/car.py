"""Old Car Price Prediction - preprocessing, EDA, encoding, model.

Task: regress car price (in rupees) from features. The raw columns
contain messy strings: '10.03 Lakh', '86,226 kms', '1956 cc', '5 Seats'.
We clean/parse these, label-encode categoricals, train a
RandomForestRegressor on the log-transformed price (for stability
against heavy right-skew / outliers), and pickle the bundle.
"""
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import common as C

DOMAIN = "car"
CSV = os.path.join(C.DATA_DIR, "car", "car_price.csv")


def parse_price(s):
    """'10.03 Lakh' / '1.20 Crore' -> rupees float."""
    if pd.isna(s):
        return np.nan
    s = str(s).replace(",", "").strip()
    m = re.search(r"([\d.]+)\s*(lakh|crore)?", s, re.IGNORECASE)
    if not m:
        return np.nan
    val = float(m.group(1))
    unit = (m.group(2) or "lakh").lower()
    if unit == "crore":
        val *= 1e7
    else:  # lakh
        val *= 1e5
    return val


def parse_kms(s):
    if pd.isna(s):
        return np.nan
    m = re.search(r"([\d.]+)", str(s).replace(",", ""))
    return float(m.group(1)) if m else np.nan


def parse_cc(s):
    if pd.isna(s):
        return np.nan
    m = re.search(r"([\d.]+)", str(s))
    return float(m.group(1)) if m else np.nan


def parse_seats(s):
    if pd.isna(s):
        return np.nan
    m = re.search(r"(\d+)", str(s))
    return float(m.group(1)) if m else np.nan


def run():
    rep = C.Report("car")
    rep.section("STEP 1 - DATA COLLECTION")
    df = pd.read_csv(CSV)
    rep.add(f"car_price.csv : {df.shape[0]} rows x {df.shape[1]} cols")

    rep.section("STEP 2 - DATA UNDERSTANDING")
    rep.add(C.data_understanding(df, "car dataset"))

    rep.section("STEP 3 - DATA CLEANING")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    rep.add("Dropped index column 'Unnamed: 0'")
    df["price"] = df["car_prices_in_rupee"].apply(parse_price)
    df["kms"] = df["kms_driven"].apply(parse_kms)
    df["engine_cc"] = df["engine"].apply(parse_cc)
    df["seats"] = df["Seats"].apply(parse_seats)
    rep.add("Parsed price -> rupees (Lakh/Crore), kms, engine cc, seats")
    before = len(df)
    df = df.dropna(subset=["price"]).copy()
    rep.add(f"Dropped rows with unparseable price: {before - len(df)}")
    # Remove clearly erroneous outliers (used-car prices >= 5 Crore INR are
    # data errors given this dataset's scale)
    n_out = int((df["price"] >= 5e7).sum())
    df = df[df["price"] < 5e7].copy()
    rep.add(f"Removed {n_out} erroneous price outliers (>= 5 Cr INR)")
    # fill remaining numeric misses with median
    for col in ["kms", "engine_cc", "seats"]:
        miss = int(df[col].isnull().sum())
        df[col] = df[col].fillna(df[col].median())
        if miss:
            rep.add(f"Filled {miss} missing '{col}' with median")
    # ownership -> numeric ordinal
    own_map = {"1st Owner": 1, "2nd Owner": 2, "3rd Owner": 3,
               "4th Owner": 4, "5th Owner": 5}
    df["ownership_num"] = df["ownership"].map(own_map).fillna(3)
    rep.add("Mapped 'ownership' -> ordinal 1..5")

    rep.section("STEP 4 - FEATURE ENGINEERING & ENCODING")
    le_fuel = LabelEncoder()
    df["fuel_enc"] = le_fuel.fit_transform(df["fuel_type"])
    le_trans = LabelEncoder()
    df["trans_enc"] = le_trans.fit_transform(df["transmission"])
    rep.add(f"Encoded 'fuel_type'    -> {list(le_fuel.classes_)}")
    rep.add(f"Encoded 'transmission' -> {list(le_trans.classes_)}")
    df["car_age"] = 2025 - df["manufacture"]
    rep.add("Added 'car_age' = 2025 - manufacture year")
    # brand from car_name
    df["brand"] = df["car_name"].str.split().str[0]
    le_brand = LabelEncoder()
    df["brand_enc"] = le_brand.fit_transform(df["brand"])
    rep.add(f"Extracted 'brand' -> {df['brand'].nunique()} brands encoded")

    Xcols = ["kms", "engine_cc", "seats", "ownership_num",
             "fuel_enc", "trans_enc", "car_age", "brand_enc"]
    X = df[Xcols].copy()
    y = np.log1p(df["price"].values)  # log-transform target for stability
    rep.add("Log-transformed price target (log1p) for stable regression")
    rep.add(f"Final feature matrix    : {X.shape}")

    rep.section("STEP 5 - VISUALISATION")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log1p(df["price"]), bins=40, kde=True, ax=ax, color="#cb2d3e")
    ax.set_title("Car Price Distribution (log scale)")
    C.save_fig(fig, DOMAIN, "price_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(x="car_age", y="price", data=df, ax=ax, alpha=0.4, color="#cb2d3e")
    ax.set_title("Price vs Car Age")
    C.save_fig(fig, DOMAIN, "price_vs_age.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(x="fuel_type", y="price", data=df, ax=ax, color="#cb2d3e")
    ax.set_title("Price by Fuel Type")
    plt.xticks(rotation=0)
    C.save_fig(fig, DOMAIN, "price_by_fuel.png")
    corr = df[Xcols + ["price"]].corr()["price"].drop("price").sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    corr.plot.barh(ax=ax, color="#cb2d3e")
    ax.set_title("Feature Correlation with Price")
    C.save_fig(fig, DOMAIN, "correlation_with_price.png")

    rep.section("STEP 6 - SPLIT TRAIN/TEST")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rep.add(f"Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}")

    rep.section("STEP 7 - MODEL TRAINING & SAVE")
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred_log = model.predict(X_te)
    # metrics in original INR space
    pred = np.expm1(pred_log)
    y_true = np.expm1(y_te)
    r2 = r2_score(y_true, pred)
    mae = mean_absolute_error(y_true, pred)
    rep.add(f"Test R2 (INR) : {r2:.4f}")
    rep.add(f"Test MAE (INR): {mae:.0f}")
    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="#cb2d3e")
    ax.set_title("Feature Importance (price prediction)")
    ax.invert_yaxis()
    C.save_fig(fig, DOMAIN, "feature_importance.png")

    bundle = {
        "model": model,
        "le_fuel": le_fuel,
        "le_trans": le_trans,
        "le_brand": le_brand,
        "feature_columns": list(X.columns),
        "ownership_map": own_map,
        "target_log": True,
        "metrics": {"r2": r2, "mae": mae},
    }
    C.save_pickle(bundle, "car_model.pkl")
    C.save_processed_csv(df[["car_name", "brand", "fuel_type", "transmission",
                              "ownership", "car_age", "kms", "engine_cc",
                              "seats", "price"]], "car_clean.csv")
    C.save_report(rep.finalize(), "car_report.txt")
    print("CAR pipeline complete.\n")
