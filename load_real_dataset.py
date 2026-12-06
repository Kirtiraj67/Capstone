import json
import urllib.request
import numpy as np
import pandas as pd
from data_processing import extract_window_features

# Raw URL for the real Indian Railways dataset (MIT License)
TRAINS_JSON_URL = (
    "https://raw.githubusercontent.com/prasenjit-27/Indian-Railway-Data/main/trains.json"
)

# Map real Indian Railways train categories to priority weights
TYPE_PRIORITY_MAP = {
    "Raj": 4,   # Rajdhani
    "Drnt": 4,  # Duronto
    "Shtb": 4,  # Shatabdi
    "VB": 4,    # Vande Bharat
    "SF": 3,    # Superfast
    "GR": 3,    # Garib Rath
    "Exp": 3,   # Express
    "Pass": 2,  # Passenger
    "MEMU": 2,
    "DEMU": 2,
}


def load_real_trains_json(local_path: str = "trains.json") -> list:
    """Download trains.json if not already present locally, then load it."""
    try:
        with open(local_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print("Downloading real Indian Railways dataset (trains.json)...")
        urllib.request.urlretrieve(TRAINS_JSON_URL, local_path)
        with open(local_path, "r", encoding="utf-8") as f:
            return json.load(f)


def build_real_block_schedules(trains_data: list, top_n_blocks: int = 30) -> pd.DataFrame:
    """
    Convert real train stoppages into consecutive station-to-station block sections
    and keep the top N busiest blocks for focused optimization.
    """
    records = []

    for train in trains_data:
        train_id = str(train.get("trainNumber", ""))
        train_type = str(train.get("type", "Exp"))
        priority = TYPE_PRIORITY_MAP.get(train_type, 2)
        route = train.get("completeOrderedRoute", [])

        for i in range(len(route) - 1):
            curr_stop = route[i]
            next_stop = route[i + 1]

            from_stn = curr_stop.get("stationCode")
            to_stn = next_stop.get("stationCode")
            dep_time = curr_stop.get("departureTime") or curr_stop.get("arrivalTime")

            if not from_stn or not to_stn or not dep_time or dep_time == "None":
                continue

            try:
                scheduled_hour = int(str(dep_time).split(":")[0]) % 24
            except ValueError:
                continue

            block_id = f"{from_stn}-{to_stn}"
            records.append({
                "train_id": train_id,
                "train_type": train_type,
                "priority_weight": priority,
                "block_id": block_id,
                "scheduled_hour": scheduled_hour,
            })

    df = pd.DataFrame(records)

    # Focus on the top N busiest real railway block sections
    busiest_blocks = df["block_id"].value_counts().head(top_n_blocks).index.tolist()
    df = df[df["block_id"].isin(busiest_blocks)].copy()

    # Assign numeric block index for ML features
    block_to_idx = {b: idx + 1 for idx, b in enumerate(busiest_blocks)}
    df["block_idx"] = df["block_id"].map(block_to_idx)

    return df.reset_index(drop=True)


def build_maintenance_training_data(schedule_df: pd.DataFrame, num_samples: int = 2000) -> pd.DataFrame:
    """Create training samples grounded in the real traffic distribution."""
    np.random.seed(42)
    blocks = schedule_df["block_id"].unique()
    rows = []

    for _ in range(num_samples):
        block_id = np.random.choice(blocks)
        duration = int(np.random.choice([2, 3, 4, 5, 6]))
        start_hour = int(np.random.randint(0, 24 - duration + 1))

        feats = extract_window_features(schedule_df, block_id, start_hour, duration)
        base_delay = (
            feats["trains_affected"] * 5.2
            + feats["priority_weight_sum"] * 2.5
            + feats["is_peak_hour"] * 15.0
            + duration * 2.0
        )
        total_delay_min = max(0.0, round(base_delay + np.random.normal(0, 5.0), 1))
        has_conflict = int((feats["high_priority_trains"] >= 3) or (total_delay_min >= 65.0))

        feats["total_delay_min"] = total_delay_min
        feats["has_conflict"] = has_conflict
        rows.append(feats)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    trains = load_real_trains_json()
    real_schedules = build_real_block_schedules(trains, top_n_blocks=30)
    history = build_maintenance_training_data(real_schedules)

    real_schedules.to_csv("train_schedules.csv", index=False)
    history.to_csv("historical_maintenance.csv", index=False)

    print("Top 5 busiest real Indian Railways block sections:")
    print(real_schedules["block_id"].value_counts().head(5))
    print(f"\nSaved train_schedules.csv ({len(real_schedules)} rows)")
    print(f"Saved historical_maintenance.csv ({len(history)} rows)")
