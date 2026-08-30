"""Run all five domain preprocessing pipelines in sequence.

Each pipeline performs, per domain:
  STEP 1  Data collection
  STEP 2  Data understanding (schema, dtypes, missing, describe)
  STEP 3  Data cleaning (fill / drop missing, parse messy fields)
  STEP 4  Encoding & feature engineering
  STEP 5  Visualisation (saved as PNG graphs)
  STEP 6  Train/test split
  STEP 7  Model training, save pickle + processed CSV + report

Usage:  .venv\\Scripts\\python.exe preprocessing/run_all.py
"""
import time
import importlib

PIPELINES = ["anime", "career", "crop", "car", "student"]

if __name__ == "__main__":
    print("=" * 70)
    print("RUNNING ALL FIVE PREPROCESSING PIPELINES")
    print("=" * 70)
    t0 = time.time()
    for name in PIPELINES:
        print(f"\n##### PIPELINE: {name.upper()} #####")
        t1 = time.time()
        mod = importlib.import_module(name)
        mod.run()
        print(f"[{name}] elapsed {time.time()-t1:.1f}s")
    print("\n" + "=" * 70)
    print(f"ALL PIPELINES DONE in {time.time()-t0:.1f}s")
    print("Outputs -> output/models/*.pkl , output/graphs/* , "
          "output/processed/* , output/reports/*")
    print("=" * 70)
