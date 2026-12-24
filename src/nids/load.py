import zipfile

import numpy as np
import pandas as pd

# Functions for loading and saving data in CSV and Parquet formats


# Strip spaces from the column names and store decimals as float32, which takes half the memory
def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes("float"):
        df[col] = df[col].astype("float32")
    return df


def load_csvs(paths: list[str]) -> pd.DataFrame:
    dfs = [_tidy(pd.read_csv(p, low_memory=False)) for p in paths]
    return pd.concat(dfs, ignore_index=True)


# Take a random sample of every CSV inside a zip, without ever unzipping it to disk
def sample_csvs_in_zip(
    zip_path: str,
    frac: float = 0.05,
    max_rows_per_file: int = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)   # one shared generator, so each chunk gets different random picks

    samples = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            print(f"Sampling {name}...", flush=True)

            # Read 250,000 rows at a time and keep a few from each, so memory never fills up
            with zf.open(name) as f:
                chunks = pd.read_csv(f, chunksize=250_000, low_memory=False)
                kept = [chunk.sample(frac=frac, random_state=rng) for chunk in chunks]
            day = pd.concat(kept, ignore_index=True)

            # Apply the cap at the end. Stopping early would keep the morning and miss later attacks.
            if len(day) > max_rows_per_file:
                day = day.sample(max_rows_per_file, random_state=rng)
            samples.append(_tidy(day))

    return pd.concat(samples, ignore_index=True)


def to_parquet(df: pd.DataFrame, path: str) -> None:
    df.to_parquet(path, index=False)


def read_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)