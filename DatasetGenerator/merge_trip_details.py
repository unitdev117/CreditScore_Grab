import os
import math
import sys
import pandas as pd

def main():
    """Main function to execute the merge and sharding process."""
    
    # --- Hardcoded Parameters ---
    trips_csv_path = r"D:\Code\Projects\Nova Score\DatasetCSV\trips.csv"
    driving_csv_path = r"D:\Code\Projects\Nova Score\DatasetCSV\driving_behaviour.csv"
    output_dir_path = r"D:\Code\Projects\Nova Score\Sharded_Parquet"
    select_fields_driving = "trip_id,safety_score,incident_flag"
    join_on_key = "trip_id"
    shard_size_rows = 5000000

    # --- 1. Create Output Directory ---
    print(f"Ensuring output directory exists: {output_dir_path}")
    os.makedirs(output_dir_path, exist_ok=True)

    # --- 2. Load DataFrames ---
    print(f"Loading trips data from: {trips_csv_path}")
    try:
        trips_df = pd.read_csv(trips_csv_path)
        print(f"Loaded {len(trips_df)} records from trips data.")
    except FileNotFoundError:
        print(f"Error: Trips CSV file not found at {trips_csv_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading driving behaviour data from: {driving_csv_path}")
    try:
        driving_df = pd.read_csv(driving_csv_path)
        print(f"Loaded {len(driving_df)} records from driving data.")
    except FileNotFoundError:
        print(f"Error: Driving behaviour CSV file not found at {driving_csv_path}", file=sys.stderr)
        sys.exit(1)

    # --- 3. Select and Prepare Driving Data ---
    selected_fields = [field.strip() for field in select_fields_driving.split(',')]
    
    if join_on_key not in selected_fields:
        selected_fields.insert(0, join_on_key)
        print(f"Added join key '{join_on_key}' to the list of selected fields.")

    missing_cols = [col for col in selected_fields if col not in driving_df.columns]
    if missing_cols:
        print(f"Error: The following columns are not in the driving CSV: {', '.join(missing_cols)}", file=sys.stderr)
        sys.exit(1)
        
    driving_subset_df = driving_df[selected_fields]
    print(f"Selected columns from driving data: {', '.join(selected_fields)}")

    # --- 4. Merge DataFrames ---
    print(f"Merging the two datasets on '{join_on_key}'...")
    merged_df = pd.merge(trips_df, driving_subset_df, on=join_on_key, how="inner")
    print(f"Merge complete. Resulting dataset has {len(merged_df)} records.")

    if merged_df.empty:
        print("Warning: The merged dataframe is empty. No Parquet files will be written.")
        return

    # --- 5. Shard and Write to Parquet ---
    num_rows = len(merged_df)
    num_shards = math.ceil(num_rows / shard_size_rows)

    print(f"Writing {num_rows} records into {num_shards} Parquet shards of size {shard_size_rows}...")

    for i in range(num_shards):
        start_row = i * shard_size_rows
        end_row = start_row + shard_size_rows
        shard_df = merged_df.iloc[start_row:end_row]
        
        shard_filename = f"merged_trip_details_{i}.parquet"
        shard_filepath = os.path.join(output_dir_path, shard_filename)
        
        try:
            shard_df.to_parquet(shard_filepath, index=False)
            print(f"  - Successfully wrote shard {i+1}/{num_shards} to {shard_filepath}")
        except Exception as e:
            print(f"Error writing shard {i+1} to {shard_filepath}: {e}", file=sys.stderr)
            sys.exit(1)

    print("\n--- Process Complete ---")
    print(f"All data has been successfully merged and saved in {output_dir_path}")
    print("------------------------")


if __name__ == "__main__":
    main()