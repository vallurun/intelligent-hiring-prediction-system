
import argparse, joblib, pandas as pd
from ihps.features import build_features

def main(args):
    model = joblib.load(args.model_path)
    df = pd.read_parquet(args.input)
    X = build_features(df)
    df["score"] = model.predict_proba(X)[:,1]
    df.to_parquet(args.output, index=False)
    print(f"Wrote {args.output} with {len(df)} rows.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="models/latest_model.pkl")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    main(args)
