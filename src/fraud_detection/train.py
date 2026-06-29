import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR_CANDIDATES = [
    ROOT / "ieee-fraud-detection",
    ROOT.parent / "ieee-fraud-detection",
    Path("ieee-fraud-detection"),
]
MODEL_PATH = ROOT / "models" / "lgbm_model.joblib"


def reduce_mem(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]):
            df[col] = df[col].fillna("missing")
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float32")
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype("int32")
    return df


def add_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    if "TransactionAmt" in df.columns:
        df["TransactionAmt_log"] = np.log1p(df["TransactionAmt"]).astype("float32")

    if "TransactionDT" in df.columns:
        df["DT_D"] = (df["TransactionDT"] // (24 * 60 * 60)).astype("int32")
        df["DT_W"] = (df["DT_D"] // 7).astype("int16")
        df["DT_M"] = (df["DT_D"] // 30).astype("int16")
        df["DT_hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int8")
        df["DT_dayofweek"] = ((df["DT_D"] + 4) % 7).astype("int8")

    for col in ["card1", "card2", "card3", "card5", "addr1", "addr2"]:
        if col in df.columns:
            freq = df[col].value_counts(dropna=False)
            df[col + "_freq"] = df[col].map(freq).astype("int32")

    if {"card1", "addr1"}.issubset(df.columns):
        df["card1_addr1"] = (
            df["card1"].astype("int64") * 1000 + df["addr1"].astype("int64")
        ).astype("int64")

    return df


def fill_remaining_nas(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        X[col] = X[col].fillna(0)
    return X


def evaluate_model(name: str, y_true: pd.Series, y_pred_proba: np.ndarray) -> dict:
    roc = roc_auc_score(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    print(f"{name}: ROC-AUC={roc:.4f}, PR-AUC={pr_auc:.4f}")
    return {"roc_auc": roc, "pr_auc": pr_auc}


def load_data(data_dir: Path) -> pd.DataFrame:
    train_trans = pd.read_csv(data_dir / "train_transaction.csv")
    train_id = pd.read_csv(data_dir / "train_identity.csv")
    df = train_trans.merge(train_id, on="TransactionID", how="left")
    return df


def main() -> None:
    DATA_DIR = None
    for candidate in DATA_DIR_CANDIDATES:
        if candidate.exists() and candidate.is_dir():
            DATA_DIR = candidate
            break

    if DATA_DIR is None:
        raise FileNotFoundError(
            "Dataset directory not found. Create an 'ieee-fraud-detection' folder with "
            "train_transaction.csv and train_identity.csv."
        )

    required_files = [DATA_DIR / "train_transaction.csv", DATA_DIR / "train_identity.csv"]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing dataset files: {missing_files}")

    df = load_data(DATA_DIR)
    df = reduce_mem(df)
    df = add_feature_engineering(df)

    target_col = "isFraud"
    drop_cols = [target_col, "TransactionDT", "TransactionID"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target_col].astype("int8")

    split_time = df["TransactionDT"].quantile(0.8)
    train_idx = df["TransactionDT"] <= split_time
    val_idx = df["TransactionDT"] > split_time

    X_train = fill_remaining_nas(X.loc[train_idx])
    X_val = fill_remaining_nas(X.loc[val_idx])
    y_train = y.loc[train_idx]
    y_val = y.loc[val_idx]

    pos_rate = y_train.mean()
    scale_pos_weight = (1 - pos_rate) / pos_rate if pos_rate > 0 else 1.0

    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=0,
    )

    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc")

    y_val_proba = model.predict_proba(X_val)[:, 1]
    evaluate_model("LightGBM", y_val, y_val_proba)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
