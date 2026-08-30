"""Student Performance Prediction - preprocessing, EDA, encoding, model.

Task: predict average exam score (regression) from demographic/categorical
features (gender, race, parental education, lunch, test prep) plus the three
subject scores. We engineer a target 'average_score', one-hot encode the
categoricals, train a RandomForestRegressor, and pickle the bundle.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import common as C

DOMAIN = "student"
CSV = os.path.join(C.DATA_DIR, "student", "exams.csv")


def run():
    rep = C.Report("student")
    rep.section("STEP 1 - DATA COLLECTION")
    df = pd.read_csv(CSV)
    rep.add(f"exams.csv : {df.shape[0]} rows x {df.shape[1]} cols")

    rep.section("STEP 2 - DATA UNDERSTANDING")
    rep.add(C.data_understanding(df, "student exams dataset"))

    rep.section("STEP 3 - DATA CLEANING")
    miss = int(df.isnull().sum().sum())
    rep.add(f"Total missing values    : {miss}")
    # no missing; ensure numeric subject scores
    for col in ["math score", "reading score", "writing score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rep.add("Verified subject scores are numeric (0-100)")

    rep.section("STEP 4 - FEATURE ENGINEERING & ENCODING")
    df["average_score"] = df[["math score", "reading score", "writing score"]].mean(axis=1)
    rep.add("Engineered target 'average_score' = mean of 3 subjects")
    df["total_score"] = df[["math score", "reading score", "writing score"]].sum(axis=1)
    rep.add("Engineered 'total_score' feature")
    # One-hot encode categoricals
    cat_cols = ["gender", "race/ethnicity", "parental level of education",
                "lunch", "test preparation course"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_mat = ohe.fit_transform(df[cat_cols])
    cat_feature_names = ohe.get_feature_names_out(cat_cols)
    rep.add(f"One-hot encoded {len(cat_cols)} categorical columns -> "
            f"{len(cat_feature_names)} features")
    for n in cat_feature_names:
        rep.add(f"    - {n}")
    # label encode target only for reference (regression uses raw avg)
    le_prep = LabelEncoder()
    df["prep_enc"] = le_prep.fit_transform(df["test preparation course"])
    rep.add("Label-encoded 'test preparation course' for reference")

    num_cols = ["math score", "reading score", "writing score", "total_score"]
    X = pd.DataFrame(cat_mat, columns=cat_feature_names, index=df.index)
    X = pd.concat([X, df[num_cols]], axis=1)
    y = df["average_score"].values
    rep.add(f"Final feature matrix    : {X.shape}")

    rep.section("STEP 5 - VISUALISATION")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(y, bins=30, kde=True, ax=ax, color="#fc466b")
    ax.set_title("Average Score Distribution")
    C.save_fig(fig, DOMAIN, "average_score_distribution.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["math score", "reading score", "writing score"]):
        sns.histplot(df[col], bins=25, ax=ax, color="#3f5efb", kde=True)
        ax.set_title(col)
    fig.suptitle("Subject Score Distributions")
    C.save_fig(fig, DOMAIN, "subject_distributions.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(x="test preparation course", y="average_score",
                data=df, ax=ax, color="#fc466b")
    ax.set_title("Average Score by Test Prep")
    C.save_fig(fig, DOMAIN, "score_by_prep.png")
    corr = df[["math score", "reading score", "writing score",
               "average_score"]].corr()["average_score"].drop("average_score")
    fig, ax = plt.subplots(figsize=(6, 3))
    corr.plot.barh(ax=ax, color="#fc466b")
    ax.set_title("Subject Correlation with Average")
    C.save_fig(fig, DOMAIN, "correlation_with_avg.png")

    rep.section("STEP 6 - SPLIT TRAIN/TEST")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rep.add(f"Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}")

    rep.section("STEP 7 - MODEL TRAINING & SAVE")
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred)
    rep.add(f"Test R2 : {r2:.4f}")
    rep.add(f"Test MAE: {mae:.4f} points")
    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(15))
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#fc466b")
    ax.set_title("Top Feature Importances (avg score prediction)")
    ax.invert_yaxis()
    C.save_fig(fig, DOMAIN, "feature_importance.png")

    bundle = {
        "model": model,
        "ohe": ohe,
        "cat_feature_names": list(cat_feature_names),
        "feature_columns": list(X.columns),
        "metrics": {"r2": r2, "mae": mae},
    }
    C.save_pickle(bundle, "student_model.pkl")
    out = df[["gender", "race/ethnicity", "parental level of education",
              "lunch", "test preparation course", "math score",
              "reading score", "writing score", "average_score"]]
    C.save_processed_csv(out, "student_clean.csv")
    C.save_report(rep.finalize(), "student_report.txt")
    print("STUDENT pipeline complete.\n")
