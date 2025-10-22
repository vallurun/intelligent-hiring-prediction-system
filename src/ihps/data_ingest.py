
import pandas as pd
import numpy as np
from ihps.utils import write_parquet

def synthesize_ats_events(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "candidate_id": np.arange(n),
        "role_level": rng.integers(1,6, size=n),
        "years_exp": rng.normal(4, 2, size=n).clip(0, 40),
        "screen_score": rng.uniform(0,1,size=n),
        "onsite_score": rng.uniform(0,1,size=n),
        "location_match": rng.integers(0,2,size=n),
        "recruiter_touch_ct": rng.poisson(2,size=n),
        "converted": (rng.uniform(0,1,size=n) < 0.35).astype(int)
    })
    return df

if __name__ == "__main__":
    df = synthesize_ats_events(20000)
    write_parquet(df, "data/processed/train.parquet")
    print("Wrote data/processed/train.parquet", df.shape)
