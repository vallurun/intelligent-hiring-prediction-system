
from dataclasses import dataclass

@dataclass
class TrainConfig:
    target: str = "converted"
    id_col: str = "candidate_id"
    datetime_col: str = "event_time"
    test_size: float = 0.2
    random_state: int = 42
    model_path: str = "models/latest_model.pkl"
