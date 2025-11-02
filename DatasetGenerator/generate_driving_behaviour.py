import argparse
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
from faker import Faker

# --- General Settings ---
DEFAULT_USERS_CSV = r"D:\Code\Projects\Nova Score\DatasetCSV\users.csv"
DEFAULT_TRIPS_CSV = r"D:\Code\Projects\Nova Score\DatasetCSV\trips.csv"
DEFAULT_OUTPUT_CSV = r"D:\Code\Projects\Nova Score\DatasetCSV\driving_behaviour.csv"
DEFAULT_DAYS = 90
DEFAULT_TIMEZONE = "Asia/Kolkata"
SEED = 42

def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate a telematics driving behavior dataset.")
    parser.add_argument(
        "--users_csv",
        type=str,
        default=DEFAULT_USERS_CSV,
        help="Path to the input users CSV file."
    )
    parser.add_argument(
        "--trips_csv",
        type=str,
        default=DEFAULT_TRIPS_CSV,
        help="Path to the input trips CSV file."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_CSV,
        help="Path for the output driving_behaviour.csv file."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help="Number of past days to filter trips from."
    )
    parser.add_argument(
        "--timezone",
        type=str,
        default=DEFAULT_TIMEZONE,
        help="Timezone for date calculations."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for reproducibility."
    )
    return parser.parse_args()


def calculate_safety_score(df, weights):
    """
    Calculates the safety score based on normalized metrics and weights.
    A higher score is better.
    """
    # Normalize metrics (0-1 scale, where 1 is safest)
    # For event counts, more events should lead to a lower score.
    # We cap max values to prevent extreme outliers from skewing the normalization.
    
    # Invert event counts: (max - value) / max
    norm_hard_accel = (weights['max_events_cap']['hard_acceleration'] - df['hard_acceleration_events'].clip(upper=weights['max_events_cap']['hard_acceleration'])) / weights['max_events_cap']['hard_acceleration']
    norm_hard_brake = (weights['max_events_cap']['hard_braking'] - df['hard_braking_events'].clip(upper=weights['max_events_cap']['hard_braking'])) / weights['max_events_cap']['hard_braking']
    norm_overspeed = (weights['max_events_cap']['overspeeding'] - df['overspeeding_events'].clip(upper=weights['max_events_cap']['overspeeding'])) / weights['max_events_cap']['overspeeding']
    norm_sharp_turns = (weights['max_events_cap']['sharp_turns'] - df['sharp_turns'].clip(upper=weights['max_events_cap']['sharp_turns'])) / weights['max_events_cap']['sharp_turns']
    norm_lane_dev = (weights['max_events_cap']['lane_deviation'] - df['lane_deviation_events'].clip(upper=weights['max_events_cap']['lane_deviation'])) / weights['max_events_cap']['lane_deviation']
    norm_phone = (weights['max_events_cap']['phone_usage'] - df['phone_usage_events'].clip(upper=weights['max_events_cap']['phone_usage'])) / weights['max_events_cap']['phone_usage']
    norm_signal_violations = (weights['max_events_cap']['signal_violation'] - df['signal_violation_events'].clip(upper=weights['max_events_cap']['signal_violation'])) / weights['max_events_cap']['signal_violation']
    norm_red_light = (weights['max_events_cap']['red_light_jumps'] - df['red_light_jumps'].clip(upper=weights['max_events_cap']['red_light_jumps'])) / weights['max_events_cap']['red_light_jumps']

    # Percentage-based metrics (lower is better)
    norm_time_over_speed = (100 - df['time_over_speed_limit_%']) / 100

    # Boolean compliance (True is better)
    norm_seatbelt = df['seatbelt_compliance'].astype(float)

    # Combine with weights
    score = (
        norm_hard_accel * weights['hard_acceleration'] +
        norm_hard_brake * weights['hard_braking'] +
        norm_overspeed * weights['overspeeding'] +
        norm_time_over_speed * weights['time_over_speed_limit'] +
        norm_sharp_turns * weights['sharp_turns'] +
        norm_lane_dev * weights['lane_deviation'] +
        norm_phone * weights['phone_usage'] +
        norm_seatbelt * weights['seatbelt_compliance'] +
        norm_signal_violations * weights['signal_violation'] +
        norm_red_light * weights['red_light_jumps']
    )
    
    total_weight = sum(v for k, v in weights.items() if k != 'max_events_cap')
    
    # Scale to 0-100 and clip
    final_score = (score / total_weight) * 100
    return final_score.clip(0, 100)


def main():
    """Main function to generate the dataset."""
    args = parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(args.output)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Seeding for reproducibility
    np.random.seed(args.seed)
    Faker.seed(args.seed)
    fake = Faker()

    # #################### TUNE HERE ####################
    # Highlight the days parameter for easy editing
    DAYS_FILTER = args.days

    # Speed parameters (km/h)
    # Mix of urban and highway driving styles
    AVG_SPEED_URBAN = (40, 10)    # mean, std
    AVG_SPEED_HIGHWAY = (90, 15)  # mean, std
    URBAN_PROB = 0.6              # Probability of a trip being urban
    MAX_SPEED_FACTOR = (1.2, 1.5) # Max speed is avg_speed * random_factor
    SPEED_LIMITS_KMPH = [40, 50, 60, 80, 100, 120]

    # Event generation parameters (Poisson lambda values - average event rate)
    # Higher values mean more events on average.
    EVENT_RATES = {
        'hard_acceleration': 0.8,
        'hard_braking': 1.2,
        'sharp_turns': 0.5,
        'lane_deviation': 0.3,
        'phone_usage': 1.5,
        'signal_violation': 0.2,
        'red_light_jumps': 0.05
    }
    
    # Other feature parameters
    SEATBELT_COMPLIANCE_PROB = 0.95 # Probability of wearing a seatbelt
    AVG_ACCELERATION_MPS2 = (0, 0.5) # mean, std for normal distribution

    # Incident flag generation
    # An "aggressiveness" score is calculated. Higher score = higher incident probability.
    AGGRESSIVENESS_WEIGHTS = {
        'hard_acceleration_events': 0.1,
        'hard_braking_events': 0.1,
        'overspeeding_events': 0.2,
        'time_over_speed_limit_%': 0.01,
        'sharp_turns': 0.15,
        'phone_usage_events': 0.15,
        'red_light_jumps': 0.3
    }
    INCIDENT_BASE_PROB = 0.001 # Base probability of an incident
    INCIDENT_PROB_SCALER = 0.05 # Scales with aggressiveness score

    # Safety Score Weights (must sum to a reasonable number, they are normalized later)
    # Higher weight means the factor is more important for the final score.
    SAFETY_SCORE_WEIGHTS = {
        'hard_acceleration': 10,    # Frequent hard accelerations are risky.
        'hard_braking': 10,         # Frequent hard braking suggests tailgating or lack of foresight.
        'overspeeding': 15,         # Number of times speed limit is broken.
        'time_over_speed_limit': 15,# Percentage of time spent over speed limit.
        'sharp_turns': 10,          # Indicates aggressive cornering.
        'lane_deviation': 5,        # Can indicate distraction or drowsiness.
        'phone_usage': 10,          # Major distraction factor.
        'seatbelt_compliance': 15,  # A critical, basic safety measure.
        'signal_violation': 5,      # Not using turn signals.
        'red_light_jumps': 5,       # Extremely dangerous behavior.
        
        # Caps for normalization to prevent outliers from dominating the score
        'max_events_cap': {
            'hard_acceleration': 10,
            'hard_braking': 10,
            'overspeeding': 20,
            'sharp_turns': 8,
            'lane_deviation': 5,
            'phone_usage': 10,
            'signal_violation': 4,
            'red_light_jumps': 2
        }
    }
    # ################# END TUNE HERE #################

    # --- 1. Load Data ---
    try:
        users_df = pd.read_csv(args.users_csv)
        trips_df = pd.read_csv(args.trips_csv)
    except FileNotFoundError as e:
        print(f"Error: Input file not found - {e}. Please check the paths.", file=sys.stderr)
        sys.exit(1)

    # --- 2. Merge and Filter Trips ---
    if 'user_id' not in trips_df.columns:
        print("Warning: 'user_id' not in trips.csv. Assigning users randomly.")
        valid_user_ids = users_df['user_id'].unique()
        trips_df['user_id'] = np.random.choice(valid_user_ids, size=len(trips_df))
    else:
        # Keep only trips from users that exist in users.csv
        trips_df = trips_df[trips_df['user_id'].isin(users_df['user_id'])]

    if trips_df.empty:
        print("Error: No trips remaining after merging with users. Check user_id alignment.", file=sys.stderr)
        sys.exit(1)

    # Date filtering
    start_date_str, end_date_str = "N/A", "N/A"
    if 'trip_date' in trips_df.columns:
        try:
            tz = pytz.timezone(args.timezone)
            end_date = datetime.now(tz)
            start_date = end_date - timedelta(days=DAYS_FILTER)
            
            trips_df['trip_date'] = pd.to_datetime(trips_df['trip_date'])
            # Make timezone-aware if not already
            if trips_df['trip_date'].dt.tz is None:
                trips_df['trip_date'] = trips_df['trip_date'].dt.tz_localize(tz)
            
            initial_rows = len(trips_df)
            trips_df = trips_df[trips_df['trip_date'].between(start_date, end_date)]
            print(f"Filtered trips from {initial_rows} to {len(trips_df)} based on the last {DAYS_FILTER} days.")
            start_date_str = start_date.strftime('%Y-%m-%d')
            end_date_str = end_date.strftime('%Y-%m-%d')
        except Exception as e:
            print(f"Warning: Could not process 'trip_date'. Proceeding without date filtering. Error: {e}", file=sys.stderr)
    else:
        print("Warning: 'trip_date' column not found. Proceeding without date filtering.")

    if trips_df.empty:
        print("Error: No trips remaining after date filtering.", file=sys.stderr)
        sys.exit(1)

    num_trips = len(trips_df)
    df = trips_df[['user_id', 'trip_id']].copy()

    # --- 3. Generate Telemetry Data ---
    # Driving style (urban vs highway)
    is_urban = np.random.rand(num_trips) < URBAN_PROB
    avg_speed_params = np.where(is_urban, [AVG_SPEED_URBAN[0]], [AVG_SPEED_HIGHWAY[0]]).T
    std_speed_params = np.where(is_urban, [AVG_SPEED_URBAN[1]], [AVG_SPEED_HIGHWAY[1]]).T
    
    df['avg_speed_kmph'] = np.clip(np.random.normal(avg_speed_params, std_speed_params), 20, 140).flatten()
    df['max_speed_kmph'] = df['avg_speed_kmph'] * np.random.uniform(MAX_SPEED_FACTOR[0], MAX_SPEED_FACTOR[1], num_trips)
    
    # Overspeeding
    df['speed_limit_kmph'] = np.random.choice(SPEED_LIMITS_KMPH, num_trips)
    overspeed_factor = (df['max_speed_kmph'] / df['speed_limit_kmph']).clip(lower=1.0) - 1.0
    df['overspeeding_events'] = np.random.poisson(overspeed_factor * 5) # Scaled by how much they overspeed
    df['time_over_speed_limit_%'] = np.clip(overspeed_factor * 50, 0, 100)

    # Event Counts
    for event, rate in EVENT_RATES.items():
        df[f'{event}_events'] = np.random.poisson(rate, num_trips)

    # Other features
    df['avg_acceleration_mps2'] = np.random.normal(AVG_ACCELERATION_MPS2[0], AVG_ACCELERATION_MPS2[1], num_trips)
    df['seatbelt_compliance'] = np.random.rand(num_trips) < SEATBELT_COMPLIANCE_PROB
    
    # Rename columns to match schema
    df = df.rename(columns={
        'hard_acceleration_events': 'hard_acceleration_events',
        'hard_braking_events': 'hard_braking_events',
        'sharp_turns_events': 'sharp_turns',
        'lane_deviation_events': 'lane_deviation_events',
        'phone_usage_events': 'phone_usage_events',
        'signal_violation_events': 'signal_violation_events',
        'red_light_jumps_events': 'red_light_jumps'
    })

    # --- 4. Generate Incident Flag ---
    aggressiveness_score = (
        df['hard_acceleration_events'] * AGGRESSIVENESS_WEIGHTS['hard_acceleration_events'] +
        df['hard_braking_events'] * AGGRESSIVENESS_WEIGHTS['hard_braking_events'] +
        df['overspeeding_events'] * AGGRESSIVENESS_WEIGHTS['overspeeding_events'] +
        df['time_over_speed_limit_%'] * AGGRESSIVENESS_WEIGHTS['time_over_speed_limit_%'] +
        df['sharp_turns'] * AGGRESSIVENESS_WEIGHTS['sharp_turns'] +
        df['phone_usage_events'] * AGGRESSIVENESS_WEIGHTS['phone_usage_events'] +
        df['red_light_jumps'] * AGGRESSIVENESS_WEIGHTS['red_light_jumps']
    )
    incident_prob = INCIDENT_BASE_PROB + (aggressiveness_score * INCIDENT_PROB_SCALER)
    df['incident_flag'] = np.random.binomial(1, incident_prob.clip(0, 1)).astype(bool)

    # --- 5. Calculate Safety Score ---
    df['safety_score'] = calculate_safety_score(df, SAFETY_SCORE_WEIGHTS)

    # --- 6. Final Validation and Assembly ---
    final_schema = [
        'user_id', 'trip_id', 'avg_speed_kmph', 'hard_acceleration_events',
        'hard_braking_events', 'avg_acceleration_mps2', 'overspeeding_events',
        'max_speed_kmph', 'time_over_speed_limit_%', 'sharp_turns',
        'lane_deviation_events', 'phone_usage_events', 'seatbelt_compliance',
        'signal_violation_events', 'red_light_jumps', 'safety_score', 'incident_flag'
    ]
    
    # Ensure all columns exist, fill missing with 0 or False
    for col in final_schema:
        if col not in df.columns:
            if 'flag' in col or 'compliance' in col:
                df[col] = False
            else:
                df[col] = 0

    df = df[final_schema]
    
    # Round safety score and convert other numeric columns to int
    df['safety_score'] = df['safety_score'].round(2)
    
    int_cols = [
        'avg_speed_kmph', 'hard_acceleration_events', 'hard_braking_events',
        'avg_acceleration_mps2', 'overspeeding_events', 'max_speed_kmph',
        'time_over_speed_limit_%', 'sharp_turns', 'lane_deviation_events',
        'phone_usage_events', 'signal_violation_events', 'red_light_jumps'
    ]
    for col in int_cols:
        df[col] = df[col].astype(int)

    # Final checks
    df.drop_duplicates(subset=['trip_id'], keep='first', inplace=True)
    assert df['trip_id'].is_unique, "Validation failed: trip_id is not unique."
    assert not df['user_id'].isnull().any(), "Validation failed: user_id contains nulls."
    assert df['safety_score'].between(0, 100).all(), "Validation failed: safety_score out of [0, 100] bounds."

    # --- 7. Save to CSV ---
    df.to_csv(args.output, index=False)

    # --- 8. Print Summary ---
    print("\n--- Dataset Generation Summary ---")
    print(f"Successfully generated {len(df)} records.")
    print(f"Output saved to: {args.output}")
    print(f"Date window used: {start_date_str} to {end_date_str}")
    print(f"Average safety score: {df['safety_score'].mean():.2f}")
    incident_rate = df['incident_flag'].mean() * 100
    print(f"Incident rate: {incident_rate:.2f}%")
    print("----------------------------------")


if __name__ == "__main__":
    main()
