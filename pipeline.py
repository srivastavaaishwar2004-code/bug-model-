import pandas as pd
import numpy as np
import os


RAW_DATA_PATH = r"F:\Downloads\archive (4)\embold_train.json"
OUTPUT_PATH = r"F:\Downloads\archive (4)\processed_embold_train.json"


def ingest_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_json(path)
    print(f" Data ingested | Shape: {df.shape}")
    return df


def clean_data(df):
    df = df.drop_duplicates()
    df = df.dropna()
    print(f" Data cleaned | Shape: {df.shape}")
    return df


def feature_engineering(df):
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()

        if std != 0:
            df[col + "_scaled"] = (df[col] - mean) / std
        else:
            df[col + "_scaled"] = 0

    print("[INFO] Feature engineering completed")
    return df


def save_data(df, path):
    df.to_json(path, orient="records", indent=2)
    print(f"[ Processed data saved at:\n{path}")


def run_pipeline():
    print(" Starting Local JSON Data Pipeline")
    df = ingest_data(RAW_DATA_PATH)
    df = clean_data(df)
    df = feature_engineering(df)
    save_data(df, OUTPUT_PATH)
    print(" Pipeline completed successfully")


if __name__ == "__main__":
    run_pipeline()
