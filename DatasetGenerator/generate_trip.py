import argparse
import csv
import math
import random
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from faker import Faker

# --- CONFIGURATION ------------------------------------------------------------
# Tweak these values to change the shape of the generated data.

# --- General Settings ---
DEFAULT_DAYS = 90
DEFAULT_AVG_TRIPS_PER_USER = 5
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_USERS_CSV = r"D:\\Code\\Projects\\Nova Score\\DatasetCSV\\users.csv"
DEFAULT_OUTPUT_CSV = r"D:\\Code\\Projects\\Nova Score\\DatasetCSV\\trips.csv"
SEED = 42  # for reproducibility

# --- Fare Calculation ---
@dataclass
class FareParams:
    base_fare: float = 40.0       # ₹ base fare
    per_km: float = 12.0          # ₹ per kilometer
    per_min: float = 2.5          # ₹ per minute
    surge_min: float = 1.0        # minimum surge multiplier
    surge_max: float = 1.6        # maximum surge multiplier

# --- Categorical Data Probabilities ---
SAMPLING_WEIGHTS = {
    "route_type": {
        "values": ["commute", "short", "medium", "long", "airport"],
        "probs": [0.35, 0.25, 0.20, 0.12, 0.08],
    },
    "payment_method": {
        "values": ["UPI", "card", "wallet", "cash"],
        "probs": [0.55, 0.20, 0.15, 0.10],
    },
    "rating": {
        "values": [1, 2, 3, 4, 5],
        "probs": [0.03, 0.05, 0.15, 0.35, 0.42],
    },
    "cancellation_reason": {
        "values": ["user_no_show", "driver_cancel", "traffic", "system_error"],
        "probs": [0.35, 0.30, 0.20, 0.15],
    },
}

# --- Trip Duration & Distance Simulation ---
# Gamma distribution parameters (shape k, scale θ); mean = k*θ
DURATION_GAMMA_PARAMS = {
    "short": (2.0, 4.0),    # mean ~8 min
    "medium": (3.0, 6.0),   # mean ~18 min
    "commute": (4.0, 8.0),  # mean ~32 min
    "long": (5.0, 10.0),    # mean ~50 min
    "airport": (6.0, 10.0), # mean ~60 min
}
# Average speed (km/h) by route type
BASE_SPEED_KMH = {
    "short": 18.0, "medium": 22.0, "commute": 24.0, "long": 27.0, "airport": 30.0
}
# ------------------------------------------------------------------------------

# Global RNG seeding for reproducibility
np.random.seed(SEED)
random.seed(SEED)
Faker.seed(SEED)

# Try stdlib zoneinfo (Python 3.9+); fall back to fixed offset for compatibility
try:
    from zoneinfo import ZoneInfo
    def get_tz(tz_name: str):
        try:
            return ZoneInfo(tz_name)
        except Exception:
            return timezone(timedelta(hours=5, minutes=30))
except ImportError:
    def get_tz(tz_name: str):  # type: ignore
        return timezone(timedelta(hours=5, minutes=30))


def build_zone_list() -> List[str]:
    """Returns a list of named zones (Indian metros)."""
    return [
        "Koramangala", "Indiranagar", "Whitefield", "HSR Layout", "MG Road",
        "Andheri", "Bandra", "Powai", "Lower Parel", "Colaba",
        "Salt Lake", "Gariahat", "New Town", "Park Street", "Howrah",
        "Hitech City", "Gachibowli", "Banjara Hills", "Jubilee Hills",
        "Koregaon Park", "Baner", "Hinjewadi", "Kothrud", "Viman Nagar",
        "Connaught Place", "Gurugram Sector 29", "Noida Sector 18", "Saket"
    ]


def sample_categorical(n: int, category: str) -> np.ndarray:
    """Generic sampler for categorical data based on predefined weights."""
    config = SAMPLING_WEIGHTS[category]
    return np.random.choice(config["values"], size=n, p=config["probs"])


def sample_cancellation(n: int, cancel_rate: float = 0.08) -> np.ndarray:
    """Sample cancellation flags (~8% default rate)."""
    return (np.random.rand(n) < cancel_rate)


def clamp(x: float, lo: float, hi: float) -> float:
    """Constrain a value to a given range [lo, hi]."""
    return float(min(max(x, lo), hi))


def sample_duration_minutes(route_type: str) -> float:
    """Draw trip duration (minutes) from a Gamma distribution."""
    k, theta = DURATION_GAMMA_PARAMS.get(route_type, (3.0, 6.0))
    dur = np.random.gamma(shape=k, scale=theta)
    return clamp(dur, 5.0, 120.0)

def sample_distance_km(duration_min: float, route_type: str) -> float:
    """Simulate distance correlated with duration and route type."""
    base_speed = BASE_SPEED_KMH.get(route_type, 22.0)
    speed_kmh = np.random.normal(loc=base_speed, scale=3.0)
    raw_dist = (duration_min / 60.0) * max(8.0, speed_kmh)
    noisy = np.random.normal(loc=raw_dist, scale=0.15 * max(1.0, raw_dist))
    return clamp(noisy, 0.5, 60.0)

def compute_fare_inr(distance_km: float, duration_min: float, fare: FareParams) -> float:
    """Calculate fare based on distance, duration, and a random surge."""
    raw = fare.base_fare + fare.per_km * distance_km + fare.per_min * duration_min
    surge = np.random.uniform(fare.surge_min, fare.surge_max)
    return round(raw * surge, 2)

def isoformat_with_tz(dt: datetime) -> str:
    """Return a timezone-aware ISO 8601 string."""
    if dt.tzinfo is None:
        raise ValueError("Datetime must be timezone-aware")
    return dt.isoformat()

def gen_start_end_times(day: datetime, tz, duration_min: float, cancelled: bool) -> Tuple[datetime, datetime]:
    """Generate timezone-aware start/end times. For cancelled trips, end == start."""
    offset_seconds = np.random.randint(0, 24 * 60 * 60)
    start = datetime(day.year, day.month, day.day, tzinfo=tz) + timedelta(seconds=int(offset_seconds))
    end = start if cancelled else start + timedelta(minutes=float(duration_min))
    return start, end

def day_abbrev(dt: datetime) -> str:
    """Return the 3-letter day abbreviation (e.g., 'Mon')."""
    return dt.strftime("%a")

def load_users(users_csv: Path) -> pd.DataFrame:
    """Load user_ids from the specified CSV file."""
    if not users_csv.exists():
        raise FileNotFoundError(f"Users CSV not found at: {users_csv}")
    df_users = pd.read_csv(users_csv, dtype={"user_id": str})
    if "user_id" not in df_users.columns:
        raise ValueError("Input users CSV must contain a 'user_id' column.")
    df_users = df_users.dropna(subset=["user_id"])
    if df_users.empty:
        raise ValueError("No valid user_id rows found in the input CSV.")
    return df_users[["user_id"]].reset_index(drop=True)

def build_calendar_days(days: int, tz) -> List[datetime]:
    """Create a list of datetime objects for the last N days."""
    today = datetime.now(tz).date()
    return [datetime.combine(today - timedelta(days=d), datetime.min.time(), tz) for d in range(days)]

def run_validation_checks(df: pd.DataFrame, user_ids: List[str], tz, days: int):
    """Print a series of validation checks on the generated DataFrame."""
    print("\nValidation Checklist")
    print("--------------------")
    rows_count = len(df)

    # 1) Unique trip_id == row count
    unique_ids = df["trip_id"].nunique() if not df.empty else 0
    print(f"Unique trip_id == row count: {'PASS' if unique_ids == rows_count else 'FAIL'} ({unique_ids} vs {rows_count})")

    # 2) All user_id values exist in the input user file
    out_user_set = set(df["user_id"].unique()) if not df.empty else set()
    all_users_valid = out_user_set.issubset(set(user_ids))
    print(f"All user_id values are valid: {'PASS' if all_users_valid else 'FAIL'}")

    # 3) No negative durations/distances/fares
    for col in ["trip_duration", "trip_distance", "fare_amount"]:
        is_non_negative = df.empty or (df[col].min() >= 0)
        print(f"No negative {col}: {'PASS' if is_non_negative else f'FAIL (min={df[col].min()})'}")

    # 4) All non-cancelled trips have end > start
    if df.empty:
        print("End > Start for non-cancelled: PASS (no data)")
    else:
        non_cancelled = df[df["cancellation_flag"] == 0]
        starts = pd.to_datetime(non_cancelled["trip_start_time"])
        ends = pd.to_datetime(non_cancelled["trip_end_time"])
        valid_end_after_start = (ends > starts).all()
        print(f"End > Start for non-cancelled: {'PASS' if valid_end_after_start else 'FAIL'}")

    # 5) Date coverage
    if df.empty:
        print("Date coverage is valid: PASS (no data)")
    else:
        trip_dates = pd.to_datetime(df["trip_date"])
        got_min, got_max = trip_dates.min(), trip_dates.max()
        expected_max = datetime.now(tz).date()
        expected_min = expected_max - timedelta(days=days - 1)
        cover_pass = (got_min == expected_min) and (got_max == expected_max)
        print(f"Date coverage is valid: {'PASS' if cover_pass else 'FAIL'} (got {got_min}..{got_max}, expected {expected_min}..{expected_max})")

def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic trips dataset.")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Number of past days to generate data for.")
    parser.add_argument("--avg_trips_per_user", type=float, default=DEFAULT_AVG_TRIPS_PER_USER, help="Average trips per user per day.")
    parser.add_argument("--timezone", type=str, default=DEFAULT_TIMEZONE, help="Timezone for timestamps.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_CSV, help="Output CSV file path.")
    parser.add_argument("--users_csv", type=str, default=DEFAULT_USERS_CSV, help="Input CSV with a 'user_id' column.")
    args = parser.parse_args()

    # Setup
    fk = Faker("en_IN")
    tz = get_tz(args.timezone)
    out_csv_path = Path(args.output)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Load data and build calendar
    df_users = load_users(Path(args.users_csv))
    user_ids = df_users["user_id"].tolist()
    days_list = build_calendar_days(max(1, args.days), tz)
    zones = build_zone_list()
    fare_params = FareParams()
    rows = []

    # Main generation loop
    for uid in user_ids:
        for day in days_list:
            n_trips = np.random.poisson(lam=max(0.0, args.avg_trips_per_user))
            if n_trips <= 0:
                continue

            # Pre-sample categorical attributes for this batch of trips
            route_types = sample_categorical(n_trips, "route_type")
            pay_methods = sample_categorical(n_trips, "payment_method")
            ratings = sample_categorical(n_trips, "rating").astype(float)
            cancelled_flags = sample_cancellation(n_trips)

            for i in range(n_trips):
                is_cancelled = bool(cancelled_flags[i])
                route_type = str(route_types[i])

                # Generate trip details, conditional on cancellation
                duration_min = sample_duration_minutes(route_type) if not is_cancelled else 0.0
                distance_km = sample_distance_km(duration_min, route_type) if not is_cancelled else 0.0
                fare_amount = compute_fare_inr(distance_km, duration_min, fare_params) if not is_cancelled else 0.0
                rating = ratings[i] if not is_cancelled else float("nan")
                reason = sample_categorical(1, "cancellation_reason")[0] if is_cancelled else ""

                start_dt, end_dt = gen_start_end_times(day, tz, duration_min, is_cancelled)

                # Locations
                pickup = random.choice(zones)
                drop = random.choice([z for z in zones if z != pickup]) if len(zones) > 1 and random.random() < 0.8 else pickup

                # Tip (70% of trips have no tip)
                tip = 0.0 if np.random.rand() < 0.70 else round(float(np.random.uniform(10.0, 50.0)), 2)

                rows.append({
                    "trip_id": str(uuid.uuid4()),
                    "user_id": uid,
                    "trip_date": start_dt.date().isoformat(),
                    "trip_start_time": isoformat_with_tz(start_dt),
                    "trip_end_time": isoformat_with_tz(end_dt),
                    "day_of_week": day_abbrev(start_dt),
                    "trip_duration": round(duration_min, 2),
                    "trip_distance": round(distance_km, 3),
                    "pickup_location": pickup,
                    "dropoff_location": drop,
                    "route_type": route_type,
                    "fare_amount": round(fare_amount, 2),
                    "currency": "INR",
                    "payment_method": str(pay_methods[i]),
                    "tip_amount": tip,
                    "trip_rating": rating,
                    "cancellation_flag": int(is_cancelled),
                    "cancellation_reason": reason,
                })

    # Create and save DataFrame
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["trip_start_time"])
    df.to_csv(out_csv_path, index=False, quoting=csv.QUOTE_MINIMAL)

    # --- SUMMARY & VALIDATION ---
    print("\nSummary")
    print("-------")
    print(f"Users: {len(user_ids)}")
    print(f"Trips generated: {len(df)}")
    if days_list:
        print(f"Date range: {days_list[-1].date()} to {days_list[0].date()}")
    print(f"Timezone: {args.timezone}")
    print(f"Output written to: {out_csv_path.resolve()}")

    run_validation_checks(df, user_ids, tz, max(1, args.days))


if __name__ == "__main__":
    main()
