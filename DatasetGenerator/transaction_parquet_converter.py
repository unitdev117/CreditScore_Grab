
import pandas as pd
import os
import sys

def convert_csv_to_sharded_parquet():
    # --- Parameters ---
    input_csv_path = r"D:\Code\Projects\Nova Score\DatasetCSV\transactions.csv"
    output_dir_path = r"D:\Code\Projects\Nova Score\Sharded_Parquet"
    shard_size_rows = 5000000

    # --- 1. Create Output Directory ---
    print(f"Ensuring output directory exists: {output_dir_path}")
    os.makedirs(output_dir_path, exist_ok=True)

    # --- 2. Check for Input File ---
    if not os.path.exists(input_csv_path):
        print(f"Error: Input CSV file not found at {input_csv_path}", file=sys.stderr)
        sys.exit(1)

    # --- 3. Process in Chunks ---
    print(f"Reading CSV '{input_csv_path}' in chunks of {shard_size_rows} rows...")
    
    try:
        chunk_iterator = pd.read_csv(input_csv_path, chunksize=shard_size_rows, low_memory=False)
    except Exception as e:
        print(f"Error creating CSV chunk iterator: {e}", file=sys.stderr)
        sys.exit(1)

    # --- 4. Write Shards ---
    for i, chunk_df in enumerate(chunk_iterator):
        # The pyarrow CLI outputs files like part-0.parquet, part-1.parquet, etc.
        shard_filename = f"transaction-{i}.parquet"
        shard_filepath = os.path.join(output_dir_path, shard_filename)
        
        try:
            print(f"  - Writing shard {i} ({len(chunk_df)} rows) to {shard_filepath}...")
            chunk_df.to_parquet(shard_filepath, index=False, engine='pyarrow')
        except Exception as e:
            print(f"Error writing shard {i} to {shard_filepath}: {e}", file=sys.stderr)
            # Optionally, clean up partially written files if needed
            if os.path.exists(shard_filepath):
                os.remove(shard_filepath)
            sys.exit(1)

    print("\n--- Process Complete ---")
    print(f"Successfully converted CSV to sharded Parquet in {output_dir_path}")
    print("------------------------")


if __name__ == "__main__":
    convert_csv_to_sharded_parquet()
