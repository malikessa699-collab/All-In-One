"""Shared utilities for the five domain-specific preprocessing pipelines.

Provides helpers for: directory setup, pickle I/O, consistent plotting
(using the non-interactive Agg backend), reporting, and a small
text/CSV writer used by every pipeline so outputs stay uniform.
"""
import os
import pickle
import matplotlib
matplotlib.use("Agg")  # headless / no display backend
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "datasets")
OUT_DIR = os.path.join(BASE, "output")
MODELS_DIR = os.path.join(OUT_DIR, "models")
PROCESSED_DIR = os.path.join(OUT_DIR, "processed")
GRAPHS_DIR = os.path.join(OUT_DIR, "graphs")
REPORTS_DIR = os.path.join(OUT_DIR, "reports")


def ensure_dirs():
    for d in (MODELS_DIR, PROCESSED_DIR, GRAPHS_DIR, REPORTS_DIR):
        os.makedirs(d, exist_ok=True)


def save_pickle(obj, name):
    ensure_dirs()
    path = os.path.join(MODELS_DIR, name)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  [saved model] {path}")
    return path


def save_processed_csv(df, name):
    ensure_dirs()
    path = os.path.join(PROCESSED_DIR, name)
    df.to_csv(path, index=False)
    print(f"  [saved data]  {path}")
    return path


def save_report(text, name):
    ensure_dirs()
    path = os.path.join(REPORTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  [saved report]{path}")
    return path


def save_fig(fig, domain, fname):
    ensure_dirs()
    d = os.path.join(GRAPHS_DIR, domain)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  [saved graph] {path}")
    return path


def data_understanding(df, name):
    """Return a human-readable understanding report for a dataframe."""
    buf = []
    buf.append("=" * 70)
    buf.append(f"DATA UNDERSTANDING : {name}")
    buf.append("=" * 70)
    buf.append(f"Shape                 : {df.shape[0]} rows x {df.shape[1]} columns")
    buf.append("\nColumns / Dtypes:")
    for c in df.columns:
        buf.append(f"  - {c!r:<30} {str(df[c].dtype):<12} "
                   f"missing={int(df[c].isnull().sum())}")
    buf.append("\nMissing values total : "
               f"{int(df.isnull().sum().sum())}")
    buf.append("\nDescribe (numeric):")
    desc = df.describe(include='all').T
    buf.append(desc.to_string())
    return "\n".join(buf) + "\n"


class Report:
    """Accumulates the multi-step preprocessing narrative for one domain."""

    def __init__(self, domain):
        self.domain = domain
        self.lines = []
        self.add(f"PREPROCESSING REPORT - {domain.upper()}")
        self.add("=" * 70)

    def add(self, text):
        self.lines.append(text)

    def section(self, title):
        self.add("")
        self.add("-" * 70)
        self.add(title)
        self.add("-" * 70)

    def finalize(self):
        return "\n".join(self.lines) + "\n"
