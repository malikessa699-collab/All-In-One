"""Crop Recommendation - preprocessing, EDA, encoding, model.

Task: predict the crop (label) from N,P,K,temperature,humidity,ph,rainfall.
The data is already clean (no missing), but we still run the full
standard pipeline: understanding, scaling visual check, label-encode the
target, train a RandomForestClassifier, pickle the bundle.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

import common as C

DOMAIN = "crop"
CSV = os.path.join(C.DATA_DIR, "crop", "Crop_recommendation.csv")
TARGET = "label"


def run():
    rep = C.Report("crop")
    rep.section("STEP 1 - DATA COLLECTION")
    df = pd.read_csv(CSV)
    rep.add(f"Crop_recommendation.csv : {df.shape[0]} rows x {df.shape[1]} cols")

    rep.section("STEP 2 - DATA UNDERSTANDING")
    rep.add(C.data_understanding(df, "crop dataset"))

    rep.section("STEP 3 - DATA CLEANING")
    miss = int(df.isnull().sum().sum())
    rep.add(f"Total missing values    : {miss}")
    dup = int(df.duplicated().sum())
    if dup:
        df = df.drop_duplicates().reset_index(drop=True)
    rep.add(f"Duplicate rows removed  : {dup}")
    # sanity ranges
    for col in ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]:
        lo, hi = df[col].min(), df[col].max()
        rep.add(f"  {col:<12} range [{lo:.2f}, {hi:.2f}]")

    rep.section("STEP 4 - FEATURE ENGINEERING & ENCODING")
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])
    rep.add(f"Target '{TARGET}' -> {len(le.classes_)} classes: {list(le.classes_)}")
    X = df.drop(columns=[TARGET]).copy()
    # numerical only; apply StandardScaler for model stability
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    Xs = pd.DataFrame(Xs, columns=X.columns)
    rep.add("Applied StandardScaler to 7 numeric features")
    rep.add(f"Final feature matrix    : {Xs.shape}")

    rep.section("STEP 5 - VISUALISATION")
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    for i, col in enumerate(X.columns):
        sns.histplot(df[col], bins=30, ax=axes[i], color="#56ab2f", kde=True)
        axes[i].set_title(col)
    for j in range(len(X.columns), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Crop Feature Distributions")
    C.save_fig(fig, DOMAIN, "feature_distributions.png")
    # mean of each feature per crop (top 5 crops) - heatmap
    means = df.groupby(TARGET).mean().iloc[:, :7]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(means, cmap="YlGn", annot=True, fmt=".1f", ax=ax)
    ax.set_title("Mean Feature Values per Crop")
    C.save_fig(fig, DOMAIN, "feature_means_heatmap.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    df[TARGET].value_counts().plot.bar(ax=ax, color="#56ab2f")
    ax.set_title("Crop Class Distribution")
    plt.xticks(rotation=45, ha="right")
    C.save_fig(fig, DOMAIN, "crop_distribution.png")

    rep.section("STEP 6 - SPLIT TRAIN/TEST")
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xs, y, test_size=0.2, random_state=42, stratify=y)
    rep.add(f"Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}")

    rep.section("STEP 7 - MODEL TRAINING & SAVE")
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    rep.add(f"Test accuracy: {acc:.4f}")
    rep.add("\nClassification report (test):")
    rep.add(classification_report(y_te, pred, target_names=le.classes_, zero_division=0))
    # feature importance
    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.plot.barh(ax=ax, color="#56ab2f")
    ax.set_title("Feature Importance (crop prediction)")
    ax.invert_yaxis()
    C.save_fig(fig, DOMAIN, "feature_importance.png")

    bundle = {
        "model": model,
        "scaler": scaler,
        "le": le,
        "feature_columns": list(X.columns),
        "target_classes": list(le.classes_),
        "metrics": {"accuracy": acc},
    }
    C.save_pickle(bundle, "crop_model.pkl")
    out = df.copy()
    out[TARGET] = le.inverse_transform(y)
    C.save_processed_csv(out, "crop_clean.csv")
    C.save_report(rep.finalize(), "crop_report.txt")
    print("CROP pipeline complete.\n")
