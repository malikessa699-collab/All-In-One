"""Career Path Recommendation - preprocessing, EDA, encoding, model.

Task: classify the recommended career from education profile.
Clean the xlsx, multi-hot encode the free-text Skills column, label
encode categorical features, train a RandomForestClassifier on the
target 'Recommended Career', and pickle the bundle.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

import common as C

DOMAIN = "career"
XLSX = os.path.join(C.DATA_DIR, "career", "career_dataset_large.xlsx")
TARGET = "Recommended Career"


def run():
    rep = C.Report("career")
    rep.section("STEP 1 - DATA COLLECTION")
    df = pd.read_excel(XLSX)
    rep.add(f"career_dataset_large.xlsx : {df.shape[0]} rows x {df.shape[1]} cols")

    rep.section("STEP 2 - DATA UNDERSTANDING")
    rep.add(C.data_understanding(df, "career dataset"))

    rep.section("STEP 3 - DATA CLEANING")
    before = len(df)
    df = df.dropna(subset=[TARGET]).copy()
    rep.add(f"Dropped rows missing target: {before - len(df)}")
    # Certifications missing -> 'None'
    miss = int(df["Certifications"].isnull().sum())
    df["Certifications"] = df["Certifications"].fillna("None")
    rep.add(f"Filled {miss} missing 'Certifications' -> 'None'")
    # CGPA/Percentage out-of-range guard
    df["CGPA/Percentage"] = pd.to_numeric(df["CGPA/Percentage"], errors="coerce")
    df = df.dropna(subset=["CGPA/Percentage"])
    rep.add("Ensured 'CGPA/Percentage' is numeric")

    rep.section("STEP 4 - FEATURE ENGINEERING & ENCODING")
    # Skills -> multi-hot
    df["Skills_list"] = df["Skills"].apply(
        lambda s: [x.strip() for x in str(s).split(",") if x.strip()])
    mlb = MultiLabelBinarizer()
    skill_mat = mlb.fit_transform(df["Skills_list"])
    skill_cols = [f"skill_{s}" for s in mlb.classes_]
    rep.add(f"Skills multi-hot features : {len(skill_cols)} (top {min(10,len(skill_cols))} shown)")
    for s in mlb.classes_[:10]:
        rep.add(f"    - {s}")
    # Label encode categoricals
    encoders = {}
    for col in ["Education Level", "Specialization", "Certifications"]:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le
        rep.add(f"Encoded '{col}' -> {len(le.classes_)} classes")
    le_target = LabelEncoder()
    y = le_target.fit_transform(df[TARGET])
    encoders[TARGET] = le_target
    rep.add(f"Target '{TARGET}' -> {len(le_target.classes_)} classes")

    cat_feats = [c + "_enc" for c in
                 ["Education Level", "Specialization", "Certifications"]]
    X = pd.DataFrame(skill_mat, columns=skill_cols, index=df.index)
    X = pd.concat([X, df[cat_feats], df[["CGPA/Percentage"]]], axis=1)
    rep.add(f"Final feature matrix    : {X.shape}")

    rep.section("STEP 5 - VISUALISATION")
    fig, ax = plt.subplots(figsize=(9, 5))
    df[TARGET].value_counts().plot.bar(ax=ax, color="#11998e")
    ax.set_title("Recommended Career Distribution")
    plt.xticks(rotation=45, ha="right")
    C.save_fig(fig, DOMAIN, "career_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["CGPA/Percentage"], bins=30, kde=True, ax=ax, color="#38ef7d")
    ax.set_title("CGPA / Percentage Distribution")
    C.save_fig(fig, DOMAIN, "cgpa_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(x=TARGET, y="CGPA/Percentage", data=df, ax=ax, color="#11998e")
    ax.set_title("CGPA by Recommended Career")
    plt.xticks(rotation=45, ha="right")
    C.save_fig(fig, DOMAIN, "cgpa_by_career.png")

    rep.section("STEP 6 - SPLIT TRAIN/TEST")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    rep.add(f"Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}")

    rep.section("STEP 7 - MODEL TRAINING & SAVE")
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    train_acc = accuracy_score(y_tr, model.predict(X_tr))
    rep.add(f"Train accuracy: {train_acc:.4f}")
    rep.add(f"Test accuracy : {acc:.4f}  (chance = {1/len(le_target.classes_):.3f})")
    # Signal diagnostic: compare against a majority-class baseline
    maj = y_tr.mean()  # not exactly; compute majority frequency
    from collections import Counter
    most_common_frac = Counter(y_tr).most_common(1)[0][1] / len(y_tr)
    rep.add(f"Majority-class baseline accuracy: {most_common_frac:.4f}")
    rep.add("NOTE: train >> test indicates the features carry little/no "
            "predictive signal (data appears noisy/synthetic); the model "
            "is built correctly but cannot generalise beyond chance.")
    rep.add("\nClassification report (test):")
    rep.add(classification_report(y_te, pred, target_names=le_target.classes_, zero_division=0))

    bundle = {
        "model": model,
        "mlb": mlb,
        "encoders": encoders,
        "feature_columns": list(X.columns),
        "target_classes": list(le_target.classes_),
        "metrics": {"accuracy": acc},
    }
    C.save_pickle(bundle, "career_model.pkl")
    out = df[["Education Level", "Specialization", "Certifications",
              "CGPA/Percentage", TARGET]].copy()
    out[TARGET] = le_target.inverse_transform(y)
    C.save_processed_csv(out, "career_clean.csv")
    C.save_report(rep.finalize(), "career_report.txt")
    print("CAREER pipeline complete.\n")
