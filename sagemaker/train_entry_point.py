
# Minimal SageMaker training entry point
import joblib, os, pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def train():
    data_dir = os.environ.get("SM_CHANNEL_TRAIN","/opt/ml/input/data/train")
    model_dir = os.environ.get("SM_MODEL_DIR","/opt/ml/model")
    df = pd.read_parquet(os.path.join(data_dir,"train.parquet"))
    X = df.drop(columns=["converted"])
    y = df["converted"]
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric="auc")
    model.fit(Xtr,ytr)
    auc = roc_auc_score(yte, model.predict_proba(Xte)[:,1])
    print("AUC:", auc)
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir,"model.pkl"))

if __name__ == "__main__":
    train()
