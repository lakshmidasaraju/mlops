"""Generate the exact synthetic V1 and V2 datasets for Set 11."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

COLUMNS = [
    "record_id", "requests_per_second", "cpu_utilization",
    "pending_requests", "upstream_latency", "retry_rate",
    "active_instances", "cache_hit_rate", "promotion_active",
    "sla_breach",
]

def generate_dataset(n_records: int, seed: int, changed_conditions: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Sample independent normalized draws. V2 changes only a, c, d and e.
    a = rng.uniform(0.25 if changed_conditions else 0.0, 1.0, n_records)
    b = rng.uniform(0.0, 1.0, n_records)
    c = rng.uniform(0.25 if changed_conditions else 0.0, 1.0, n_records)
    d = rng.uniform(0.25 if changed_conditions else 0.0, 1.0, n_records)
    e = rng.uniform(0.25 if changed_conditions else 0.0, 1.0, n_records)
    f = rng.uniform(0.0, 1.0, n_records)
    g = rng.uniform(0.0, 1.0, n_records)
    h = rng.binomial(1, 0.5, n_records)

    # Map to physical ranges.
    requests = np.rint(50 + 1950 * a).astype(int)
    cpu = 10 + 90 * b
    pending = np.rint(1500 * c).astype(int)
    latency = 50 + 850 * d
    retry = 35 * e
    instances = np.rint(2 + 18 * f).astype(int)
    cache = 10 + 85 * g

    # Recompute normalized values from the physical values after rounding.
    a = (requests - 50) / 1950
    b = (cpu - 10) / 90
    c = pending / 1500
    d = (latency - 50) / 850
    e = retry / 35
    f = (instances - 2) / 18
    g = (cache - 10) / 85

    risk_score = (
        0.16 * a + 0.14 * b + 0.13 * c + 0.14 * d
        + 0.10 * e + 0.11 * (1 - f) + 0.09 * (1 - g)
        + 0.05 * h + 0.17 * a * e
    )
    noise = rng.normal(0.0, 0.09, n_records)
    target = ((risk_score + noise) >= 0.55).astype(int)

    frame = pd.DataFrame({
        "record_id": [f"{seed}_{i:04d}" for i in range(n_records)],
        "requests_per_second": requests,
        "cpu_utilization": cpu,
        "pending_requests": pending,
        "upstream_latency": latency,
        "retry_rate": retry,
        "active_instances": instances,
        "cache_hit_rate": cache,
        "promotion_active": h,
        "sla_breach": target,
    })
    return frame[COLUMNS]

def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    v1 = generate_dataset(800, 42, changed_conditions=False)
    v2 = generate_dataset(400, 43, changed_conditions=True)
    v1.to_csv(RAW_DIR / "V1.csv", index=False)
    v2.to_csv(RAW_DIR / "V2.csv", index=False)
    print(f"V1 saved: {len(v1)} rows; V2 saved: {len(v2)} rows")
    print("V1 target distribution:", v1["sla_breach"].value_counts().to_dict())
    print("V2 target distribution:", v2["sla_breach"].value_counts().to_dict())

if __name__ == "__main__":
    main()
