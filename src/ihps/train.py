
import argparse, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from ihps.features import build_features
from ihps.config import TrainConfig
from ihps.utils import write_parquet

def main(args):
    cfg = TrainConfig()
    df = pd.read_parquet(args.train_path)
    X = build_features(df)
    y = df[cfg.target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y)
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=cfg.random_state,
        eval_metric="auc"
    )
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, proba)
    print(f"Validation ROC-AUC: {auc:.4f}")
    joblib.dump(model, cfg.model_path)
    write_parquet(Xte.assign(converted=yte, proba=proba), "artifacts/val_predictions.parquet")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", default="data/processed/train.parquet")
    args = ap.parse_args()
    main(args)
