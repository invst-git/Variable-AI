"""Adapters mapping each raw dataset onto the canonical schema.

PaySim is verified against the real file. IEEE-CIS and Sparkov adapters are
written to documented schemas and guarded by require_columns, so a mismatch
raises with the actual column list instead of failing silently downstream.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import AMOUNT, LABEL, TIME, TXN_ID, Dataset, finalize, require_columns

PAYSIM_RAW = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]

PAYSIM_RISKY_TYPES = ("TRANSFER", "CASH_OUT")


def _read_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix == ".gz" and path.stem.endswith(".csv"):
        return pd.read_csv(path, compression="gzip")
    raise ValueError(f"unsupported file type: {path}")


def load_paysim(path: str | Path, risky_types_only: bool = True) -> Dataset:
    """PaySim mobile money simulator (Lopez-Rojas, Elmir & Axelsson, EMSS 2016).

    Fraud occurs only in TRANSFER and CASH_OUT. Restricting to those is a
    property of the generator, not a filtering choice that leaks labels.
    """
    path = Path(path)
    raw = _read_any(path)
    require_columns(raw, PAYSIM_RAW, f"paysim:{path.name}")

    if risky_types_only:
        raw = raw[raw["type"].isin(PAYSIM_RISKY_TYPES)]
    raw = raw.reset_index(drop=True)

    out = pd.DataFrame({
        TXN_ID: np.arange(len(raw), dtype=np.int64),
        TIME: raw["step"].to_numpy(dtype=np.float64),
        AMOUNT: raw["amount"].to_numpy(dtype=np.float64),
        LABEL: raw["isFraud"].to_numpy(dtype=np.int8),
    })

    # balance-consistency residuals: a clean transfer satisfies old - amount == new
    out["f_amount"] = raw["amount"].to_numpy(dtype=np.float64)
    out["f_old_balance_orig"] = raw["oldbalanceOrg"].to_numpy(dtype=np.float64)
    out["f_new_balance_orig"] = raw["newbalanceOrig"].to_numpy(dtype=np.float64)
    out["f_old_balance_dest"] = raw["oldbalanceDest"].to_numpy(dtype=np.float64)
    out["f_new_balance_dest"] = raw["newbalanceDest"].to_numpy(dtype=np.float64)
    out["f_err_balance_orig"] = (
        out["f_new_balance_orig"] + out["f_amount"] - out["f_old_balance_orig"]
    )
    out["f_err_balance_dest"] = (
        out["f_old_balance_dest"] + out["f_amount"] - out["f_new_balance_dest"]
    )
    out["f_hour_of_day"] = out[TIME].to_numpy() % 24
    out["f_orig_emptied"] = (out["f_new_balance_orig"] == 0).astype(np.int8)
    out["f_dest_was_empty"] = (out["f_old_balance_dest"] == 0).astype(np.int8)
    out["f_amount_ratio_orig"] = out["f_amount"] / out["f_old_balance_orig"].replace(0, np.nan)
    out["f_amount_ratio_orig"] = out["f_amount_ratio_orig"].fillna(-1.0)
    out["f_is_cash_out"] = (raw["type"] == "CASH_OUT").astype(np.int8)

    return finalize(out, name="paysim", time_unit="hour")


SPARKOV_RAW = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "gender",
    "city", "state", "zip", "lat", "long", "city_pop", "job", "dob",
    "trans_num", "unix_time", "merch_lat", "merch_long", "is_fraud",
]


def load_sparkov(paths: list[str | Path]) -> Dataset:
    """Sparkov simulated card transactions. Pass train and test parts together."""
    frames = []
    for p in paths:
        p = Path(p)
        df = _read_any(p)
        require_columns(df, SPARKOV_RAW, f"sparkov:{p.name}")
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    out = pd.DataFrame({
        TXN_ID: raw["trans_num"].astype(str).to_numpy(),
        TIME: raw["unix_time"].to_numpy(dtype=np.float64),
        AMOUNT: raw["amt"].to_numpy(dtype=np.float64),
        LABEL: raw["is_fraud"].to_numpy(dtype=np.int8),
    })

    ts = pd.to_datetime(raw["trans_date_trans_time"], errors="coerce")
    dob = pd.to_datetime(raw["dob"], errors="coerce")

    out["f_amount"] = out[AMOUNT].to_numpy()
    out["f_hour_of_day"] = ts.dt.hour.fillna(-1).to_numpy(dtype=np.float64)
    out["f_day_of_week"] = ts.dt.dayofweek.fillna(-1).to_numpy(dtype=np.float64)
    out["f_age_years"] = ((ts - dob).dt.days / 365.25).fillna(-1).to_numpy(dtype=np.float64)
    out["f_city_pop"] = raw["city_pop"].to_numpy(dtype=np.float64)
    out["f_lat"] = raw["lat"].to_numpy(dtype=np.float64)
    out["f_long"] = raw["long"].to_numpy(dtype=np.float64)
    out["f_merch_lat"] = raw["merch_lat"].to_numpy(dtype=np.float64)
    out["f_merch_long"] = raw["merch_long"].to_numpy(dtype=np.float64)
    # straight-line customer-to-merchant distance in degrees, scale-free proxy
    out["f_geo_dist"] = np.hypot(
        out["f_lat"] - out["f_merch_lat"], out["f_long"] - out["f_merch_long"]
    )
    out["f_category"] = _ordinal(raw["category"])
    out["f_gender"] = _ordinal(raw["gender"])
    out["f_state"] = _ordinal(raw["state"])
    out["f_merchant"] = _ordinal(raw["merchant"])
    out["f_job"] = _ordinal(raw["job"])

    return finalize(out, name="sparkov", time_unit="unix_seconds")


IEEE_TXN_REQUIRED = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"]


def load_ieee_cis(
    transaction_path: str | Path,
    identity_path: str | Path | None = None,
    max_features: int = 120,
) -> Dataset:
    """IEEE-CIS (Vesta) card-not-present fraud.

    Keeps numeric columns plus ordinal-encoded low-cardinality categoricals,
    ranked by non-null coverage, capped at max_features to bound memory.
    """
    tpath = Path(transaction_path)
    raw = _read_any(tpath)
    require_columns(raw, IEEE_TXN_REQUIRED, f"ieee_cis:{tpath.name}")

    if identity_path is not None:
        ipath = Path(identity_path)
        ident = _read_any(ipath)
        require_columns(ident, ["TransactionID"], f"ieee_cis:{ipath.name}")
        raw = raw.merge(ident, on="TransactionID", how="left")

    out = pd.DataFrame({
        TXN_ID: raw["TransactionID"].to_numpy(dtype=np.int64),
        TIME: raw["TransactionDT"].to_numpy(dtype=np.float64),
        AMOUNT: raw["TransactionAmt"].to_numpy(dtype=np.float64),
        LABEL: raw["isFraud"].to_numpy(dtype=np.int8),
    })

    reserved = set(IEEE_TXN_REQUIRED)
    candidates = [c for c in raw.columns if c not in reserved]
    coverage = raw[candidates].notna().mean().sort_values(ascending=False)

    # build every feature column first, concat once; inserting 120+ columns
    # one at a time fragments the block manager and is slow
    built: dict[str, np.ndarray] = {}
    for col in coverage.index:
        if len(built) >= max_features:
            break
        series = raw[col]
        if pd.api.types.is_numeric_dtype(series):
            built[f"f_{col}"] = series.astype(np.float64).fillna(-999.0).to_numpy()
        elif series.nunique(dropna=True) <= 64:
            built[f"f_{col}"] = _ordinal(series)

    amounts = out[AMOUNT].to_numpy()
    times = out[TIME].to_numpy()
    built["f_amount"] = amounts
    built["f_amount_log"] = np.log1p(amounts)
    # TransactionDT is seconds from an unspecified reference point
    built["f_hour_of_day"] = (times / 3600.0) % 24
    built["f_day_index"] = np.floor(times / 86400.0)

    out = pd.concat([out, pd.DataFrame(built, index=out.index)], axis=1)
    return finalize(out, name="ieee_cis", time_unit="seconds")


def _ordinal(series: pd.Series) -> np.ndarray:
    """Stable ordinal codes; NaN maps to -1. Trees split fine on arbitrary order."""
    codes = pd.Categorical(series.astype("object")).codes
    return np.asarray(codes, dtype=np.float64)