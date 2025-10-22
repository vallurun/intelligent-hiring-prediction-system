
import argparse, json
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

def main(args):
    df = pd.read_parquet(args.val_path)
    auc = roc_auc_score(df["converted"], df["proba"])
    y_pred = (df["proba"]>=0.5).astype(int)
    p,r,f,_ = precision_recall_fscore_support(df["converted"], y_pred, average="binary")
    report = {"roc_auc": float(auc), "precision": float(p), "recall": float(r), "f1": float(f)}
    print(json.dumps(report, indent=2))
    with open("artifacts/metrics.json","w") as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_path", default="artifacts/val_predictions.parquet")
    args = ap.parse_args()
    main(args)
