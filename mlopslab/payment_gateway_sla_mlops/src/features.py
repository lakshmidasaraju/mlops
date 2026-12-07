"""Single source of truth for training and inference feature transformations."""
import pandas as pd

RAW_FEATURES = [
    "requests_per_second", "cpu_utilization", "pending_requests",
    "upstream_latency", "retry_rate", "active_instances",
    "cache_hit_rate", "promotion_active",
]
ENGINEERED_FEATURES = [
    "request_latency_interaction",
    "retry_pending_interaction",
    "capacity_per_request",
]
ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic derived features; never uses target/noise."""
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    out = frame.copy()
    out["request_latency_interaction"] = (
        out["requests_per_second"] * out["upstream_latency"] / 1000.0
    )
    out["retry_pending_interaction"] = (
        out["retry_rate"] * out["pending_requests"] / 100.0
    )
    out["capacity_per_request"] = (
        out["active_instances"] / (out["requests_per_second"] + 1.0)
    )
    return out
