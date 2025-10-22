
import pandas as pd

FEATURES = [
    "role_level","years_exp","screen_score","onsite_score","location_match","recruiter_touch_ct"
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Simple interactions
    df["screen_x_onsite"] = df["screen_score"] * df["onsite_score"]
    df["exp_bucket"] = pd.cut(df["years_exp"], bins=[-1,1,3,5,10,50], labels=False)
    return df[FEATURES + ["screen_x_onsite","exp_bucket"]]
