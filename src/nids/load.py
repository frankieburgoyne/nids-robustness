import pandas as pd

# Functions for loading and saving data in CSV and Parquet formats

def load_csvs(paths: list[str]) -> pd.DataFrame:
    dfs = [pd.read_csv(p, low_memory=False) for p in paths]
    for df in dfs:
        df.columns = df.columns.str.strip()
        for col in df.select_dtypes("float"):
            df[col] = df[col].astype("float32")
    return pd.concat(dfs, ignore_index=True)

def to_parquet(df: pd.DataFrame, path: str) -> None:
    df.to_parquet(path, index=False)

def read_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


