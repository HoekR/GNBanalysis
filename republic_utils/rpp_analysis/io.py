from pathlib import Path
import pandas as pd
import hashlib
import json
import yaml
from typing import Tuple, Union

RESULTS = Path("results")


def make_run_hash(obj) -> str:
    """Create a short deterministic hash for a run config or object."""
    b = json.dumps(obj, sort_keys=True, default=str).encode("utf8")
    return hashlib.sha1(b).hexdigest()[:10]


def save_result(
    df: Union[pd.Series, pd.DataFrame],
    kind: str,
    name: str,
    run_config: dict,
    format: str = "parquet",
) -> Tuple[str, Path]:
    """Save a result (Series or DataFrame) under `results/{kind}/{name}/{run_hash}.{format}`.

    Supported formats: 'parquet' (default) and 'csv'. When writing CSV, a tab
    separator is used (`sep='\t'`). Also writes `results/metadata/{run_hash}.yaml`
    containing the run_config and provenance. Returns (run_hash, path).
    """
    run_hash = make_run_hash(run_config)
    tgt = RESULTS / kind / str(name)
    tgt.mkdir(parents=True, exist_ok=True)
    path = tgt / f"{run_hash}.parquet"

    # persist as parquet; sanitize types to avoid pyarrow conversion errors
    if isinstance(df, pd.Series):
        df2 = df.copy()
        # stringify index (Period/Datetime objects can cause Arrow issues)
        try:
            df2.index = df2.index.astype(str)
        except Exception:
            df2.index = df2.index.map(str)
        # coerce object values where possible
        df2 = df2.astype(object)
        # choose output format
        if format.lower() == "csv":
            try:
                df2.to_frame().to_csv(path, sep="\t", index=True)
            except Exception:
                df2 = df2.applymap(lambda v: v if pd.isna(v) else str(v))
                df2.to_frame().to_csv(path, sep="\t", index=True)
        else:
            try:
                df2.to_frame().to_parquet(path)
            except Exception:
                # as a last resort, stringify values
                df2 = df2.applymap(lambda v: v if pd.isna(v) else str(v))
                df2.to_frame().to_parquet(path)
    else:
        df2 = df.copy()
        # stringify index and column names to avoid ambiguous/None names
        try:
            df2.index = df2.index.astype(str)
        except Exception:
            df2.index = df2.index.map(str)
        df2.columns = [str(c) for c in df2.columns]

        # For object-typed columns: try numeric conversion, else stringify
        for col in list(df2.columns):
            if df2[col].dtype == object:
                try:
                    df2[col] = pd.to_numeric(df2[col], errors="raise")
                except Exception:
                    df2[col] = df2[col].astype(str)

        if format.lower() == "csv":
            try:
                df2.to_csv(path, sep="\t", index=True)
            except Exception:
                df3 = df2.applymap(lambda v: v if pd.isna(v) else str(v))
                df3.to_csv(path, sep="\t", index=True)
        else:
            try:
                df2.to_parquet(path)
            except Exception:
                # fallback: stringify entire frame
                df3 = df2.applymap(lambda v: v if pd.isna(v) else str(v))
                df3.to_parquet(path)

    meta_dir = RESULTS / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / f"{run_hash}.yaml"
    payload = {
        "kind": kind,
        "name": str(name),
        "run_hash": run_hash,
        "config": run_config,
    }
    with open(meta_path, "w", encoding="utf8") as fh:
        yaml.safe_dump(payload, fh)

    return run_hash, path


def load_result(kind: str, name: str, run_hash: str) -> Union[pd.Series, pd.DataFrame]:
    p = RESULTS / kind / str(name) / f"{run_hash}.parquet"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p)
    # try to return a Series when appropriate
    if isinstance(df, pd.DataFrame) and df.shape[1] == 1:
        return df.iloc[:, 0]
    if isinstance(df, pd.DataFrame) and df.shape[0] == 1:
        return df.iloc[0]
    return df


__all__ = ["RESULTS", "make_run_hash", "save_result", "load_result"]
