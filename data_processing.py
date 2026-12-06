import numpy as np
import pandas as pd

np.random.seed(42)

# Priority weights reflecting Indian Railways train hierarchy
PRIORITY_MAP = {
    "Vande Bharat / Rajdhani": 4,
    "Superfast / Express": 3,
    "Passenger / MEMU": 2,
    "Freight": 1,
}


def generate_train_schedules(num_blocks: int = 25, num_trains: int = 80) -> pd.DataFrame:
    """Generate simulated daily train schedules across railway blocks."""
    records = []
    train_types = list(PRIORITY_MAP.keys())
    type_probs = [0.15, 0.35, 0.30, 0.20]

    for t in range(1, num_trains + 1):
        train_id = f"T{12000 + t}"
        train_type = np.random.choice(train_types, p=type_probs)
        priority = PRIORITY_MAP[train_type]

        # Each train passes through 4 to 8 sequential blocks
        start_block = np.random.randint(1, num_blocks - 7)
        route_len = np.random.randint(4, 9)

        # Peak traffic biased toward morning (7-11) and evening (17-21)
        if np.random.rand() < 0.65:
            arrival_hour = np.random.choice([7, 8, 9, 10, 17, 18, 19, 20])
        else:
            arrival_hour = np.random.randint(0, 24)

        for step in range(route_len):
            block_id = f"B{start_block + step:02d}"
            hour = (arrival_hour + step) % 24
            records.append({
                "train_id": train_id,
                "train_type": train_type,
                "priority_weight": priority,
                "block_id": block_id,
                "block_idx": start_block + step,
                "scheduled_hour": hour,
            })

    return pd.DataFrame(records)


def extract_window_features(
    schedule_df: pd.DataFrame,
    block_id: str,
    start_hour: int,
    duration_hours: int,
) -> dict:
    """Compute operational and traffic features for a candidate maintenance window."""
    window_hours = [(start_hour + h) % 24 for h in range(duration_hours)]
    block_rows = schedule_df[schedule_df["block_id"] == block_id]
    affected = block_rows[block_rows["scheduled_hour"].isin(window_hours)]

    trains_affected = len(affected)
    high_priority_trains = int((affected["priority_weight"] >= 3).sum())
    priority_weight_sum = int(affected["priority_weight"].sum())
    peak_hours = {7, 8, 9, 10, 17, 18, 19, 20}
    is_peak_hour = int(any(h in peak_hours for h in window_hours))

    if not block_rows.empty and "block_idx" in block_rows.columns:
        block_idx = int(block_rows["block_idx"].iloc[0])
    else:
        block_idx = 0

    return {
        "block_idx": block_idx,
        "start_hour": start_hour,
        "duration_hours": duration_hours,
        "trains_affected": trains_affected,
        "high_priority_trains": high_priority_trains,
        "priority_weight_sum": priority_weight_sum,
        "is_peak_hour": is_peak_hour,
    }


def generate_historical_maintenance_data(
    schedule_df: pd.DataFrame, num_samples: int = 1500
) -> pd.DataFrame:
    """Generate historical maintenance block logs with realistic delay & conflict labels."""
    blocks = schedule_df["block_id"].unique()
    rows = []

    for _ in range(num_samples):
        block_id = np.random.choice(blocks)
        duration = int(np.random.choice([2, 3, 4, 5, 6]))
        start_hour = int(np.random.randint(0, 24 - duration + 1))

        feats = extract_window_features(schedule_df, block_id, start_hour, duration)

        # Simulated ground-truth delay (minutes) with realistic operational noise
        base_delay = (
            feats["trains_affected"] * 5.5
            + feats["priority_weight_sum"] * 2.8
            + feats["is_peak_hour"] * 18.0
            + duration * 2.0
        )
        noise = np.random.normal(0, 6.0)
        total_delay_min = max(0.0, round(base_delay + noise, 1))

        # High-disruption / conflict flag
        has_conflict = int(
            (feats["high_priority_trains"] >= 3) or (total_delay_min >= 65.0)
        )

        feats["total_delay_min"] = total_delay_min
        feats["has_conflict"] = has_conflict
        rows.append(feats)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    schedules = generate_train_schedules()
    history = generate_historical_maintenance_data(schedules)

    schedules.to_csv("train_schedules.csv", index=False)
    history.to_csv("historical_maintenance.csv", index=False)

    print(f"Saved train_schedules.csv ({len(schedules)} rows)")
    print(f"Saved historical_maintenance.csv ({len(history)} rows)")
