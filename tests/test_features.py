
import pandas as pd
from ihps.features import build_features

def test_build_features():
    df = pd.DataFrame({
        "role_level":[3],
        "years_exp":[5.0],
        "screen_score":[0.8],
        "onsite_score":[0.6],
        "location_match":[1],
        "recruiter_touch_ct":[2],
        "converted":[1]
    })
    X = build_features(df)
    assert "screen_x_onsite" in X.columns
