"""Anime Recommendation - preprocessing, EDA, encoding, model.

Approach: content-based. Clean the anime catalogue, engineer features
from genre / type / episodes / members, then train a RandomForest
regressor that predicts an anime's rating from its content features.
The fitted encoders + model are pickled for reuse.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import common as C

DOMAIN = "anime"
RATING_CSV = os.path.join(C.DATA_DIR, "anime", "rating.csv")
ANIME_CSV = os.path.join(C.DATA_DIR, "anime", "anime.csv")


def run():
    rep = C.Report("anime")
    rep.section("STEP 1 - DATA COLLECTION")
    anime = pd.read_csv(ANIME_CSV)
    ratings = pd.read_csv(RATING_CSV)  # 7.8M rows, used for EDA only
    rep.add(f"anime.csv   : {anime.shape[0]} rows x {anime.shape[1]} cols")
    rep.add(f"rating.csv  : {ratings.shape[0]} rows x {ratings.shape[1]} cols")

    rep.section("STEP 2 - DATA UNDERSTANDING")
    rep.add(C.data_understanding(anime, "anime catalogue"))

    # EDA on ratings (sampled for speed)
    rep.add("\nRatings EDA (sampled):")
    rated = ratings[ratings["rating"] != -1]["rating"]
    rep.add(f"  explicit ratings (>0): {len(rated):,}")
    rep.add(f"  unique users         : {ratings['user_id'].nunique():,}")
    rep.add(f"  unique anime rated   : {ratings['anime_id'].nunique():,}")

    rep.section("STEP 3 - DATA CLEANING")
    before = len(anime)
    # Drop rows without a target rating (cannot supervise regression)
    anime = anime.dropna(subset=["rating"]).copy()
    rep.add(f"Dropped rows missing 'rating': {before - len(anime)}")
    # Fill categorical misses with explicit Unknown
    for col in ["genre", "type", "episodes"]:
        miss = int(anime[col].isnull().sum())
        anime[col] = anime[col].fillna("Unknown")
        rep.add(f"Filled {miss} missing '{col}' -> 'Unknown'")
    # Episodes 'Unknown' -> mode, then to numeric
    anime["episodes"] = anime["episodes"].replace("Unknown", np.nan)
    ep_mode = anime["episodes"].mode().astype(str).str.replace(r"\.0$", "", regex=True).iloc[0]
    anime["episodes"] = anime["episodes"].fillna(ep_mode)
    anime["episodes"] = pd.to_numeric(anime["episodes"], errors="coerce").fillna(float(ep_mode))
    rep.add(f"Converted 'episodes' to numeric (mode={ep_mode})")

    rep.section("STEP 4 - FEATURE ENGINEERING & ENCODING")
    # Multi-label genre
    anime["genre_list"] = anime["genre"].apply(
        lambda g: [x.strip() for x in str(g).split(",") if x.strip()])
    mlb = MultiLabelBinarizer()
    genre_mat = mlb.fit_transform(anime["genre_list"])
    genre_cols = [f"genre_{g}" for g in mlb.classes_]
    rep.add(f"Genre multi-hot features : {len(genre_cols)}")
    # Label encode type
    le_type = LabelEncoder()
    anime["type_enc"] = le_type.fit_transform(anime["type"])
    rep.add(f"Type classes            : {list(le_type.classes_)}")
    anime["genre_count"] = anime["genre_list"].apply(len)
    rep.add("Added 'genre_count' feature")

    feat_num = ["episodes", "members", "genre_count", "type_enc"]
    X = pd.DataFrame(genre_mat, columns=genre_cols, index=anime.index)
    X = pd.concat([X, anime[feat_num]], axis=1)
    y = anime["rating"].values
    rep.add(f"Final feature matrix    : {X.shape}")

    rep.section("STEP 5 - VISUALISATION")
    # rating distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(y, bins=40, kde=True, ax=ax, color="#764ba2")
    ax.set_title("Anime Rating Distribution")
    C.save_fig(fig, DOMAIN, "rating_distribution.png")
    # type distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    anime["type"].value_counts().plot.bar(ax=ax, color="#667eea")
    ax.set_title("Anime Count by Type")
    plt.xticks(rotation=0)
    C.save_fig(fig, DOMAIN, "type_distribution.png")
    # top genres
    top = pd.Series([g for lst in anime["genre_list"] for g in lst]).value_counts().head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    top.plot.barh(ax=ax, color="#764ba2")
    ax.set_title("Top 15 Genres")
    ax.invert_yaxis()
    C.save_fig(fig, DOMAIN, "top_genres.png")
    # correlation of numeric features with rating
    corr = X[feat_num].assign(rating=y).corr()["rating"].drop("rating")
    fig, ax = plt.subplots(figsize=(7, 4))
    corr.sort_values().plot.barh(ax=ax, color="#667eea")
    ax.set_title("Feature Correlation with Rating")
    C.save_fig(fig, DOMAIN, "correlation_with_rating.png")

    rep.section("STEP 6 - SPLIT TRAIN/TEST")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    rep.add(f"Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}")

    rep.section("STEP 7 - MODEL TRAINING & SAVE")
    model = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred)
    rep.add(f"Test R2 : {r2:.4f}")
    rep.add(f"Test MAE: {mae:.4f}")
    # feature importance
    imp = (pd.Series(model.feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(15))
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="#764ba2")
    ax.set_title("Top Feature Importances (rating prediction)")
    ax.invert_yaxis()
    C.save_fig(fig, DOMAIN, "feature_importance.png")

    bundle = {
        "model": model,
        "mlb": mlb,
        "le_type": le_type,
        "feature_columns": list(X.columns),
        "episodes_mode": float(ep_mode),
        "metrics": {"r2": r2, "mae": mae},
    }
    C.save_pickle(bundle, "anime_model.pkl")
    C.save_processed_csv(anime[["anime_id", "name", "type", "type_enc",
                                "episodes", "members", "genre_count",
                                "rating"]], "anime_clean.csv")
    C.save_report(rep.finalize(), "anime_report.txt")
    print("ANIME pipeline complete.\n")
