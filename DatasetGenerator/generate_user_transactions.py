
import pandas as pd
import numpy as np
from faker import Faker
import uuid
import random
from datetime import datetime, timedelta
from pathlib import Path
import time

# —————————— CONFIG BLOCK ——————————
RANDOM_SEED = 42
NUM_DAYS = 90  # ← change here to control how many days to generate
AVG_TXNS_PER_USER = (1, 6)  # ← change here to control average daily transactions per user (inclusive range)
END_DATE = "today"  # if "today", end on current date; else allow YYYY-MM-DD
OUTPUT_PATH = "D:/Code/Projects/Nova Score/DatasetCSV/transactions.csv"
USER_DATA_PATH = "D:/Code/Projects/Nova Score/DatasetCSV/users.csv"
# ——————————————————————————————————

def get_date_range(end_date_str, num_days):
    """Computes the start and end dates for transaction generation."""
    if end_date_str.lower() == "today":
        end_date = datetime.now().date()
    else:
        try:
            end_date = datetime.strptime(end_date_str, "%Y-%m-%d").date()
        except ValueError:
            raise ValueError("END_DATE format is invalid. Use 'today' or 'YYYY-MM-DD'.")
    
    start_date = end_date - timedelta(days=num_days - 1)
    return start_date, end_date

def generate_diurnal_time(date_obj):
    """Generates a realistic transaction time with a diurnal pattern."""
    hour = int(np.random.normal(15, 4))  # Centered around 3 PM
    hour = max(0, min(23, hour)) # Clamp to 0-23
    
    # Peak hours adjustment
    if 8 <= hour <= 10 or 18 <= hour <= 21: # Morning/Evening rush
        if random.random() < 0.4: # Higher chance of transactions
             pass # keep hour
    elif 12 <= hour <= 15 or 19 <= hour <= 22: # Lunch/Dinner
        if random.random() < 0.3:
            pass

    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return f"{hour:02d}:{minute:02d}:{second:02d}"

def get_transaction_amount(category):
    """Generates a transaction amount based on the category."""
    if random.random() < 0.02: # Micro-transactions
        return round(random.uniform(1.0, 9.99), 2)

    amounts = {
        "Groceries": (100, 2000, 600),
        "Transport": (20, 800, 150),
        "Online Shopping": (200, 10000, 800),
        "Utilities": (300, 12000, 1500),
        "Dining": (150, 3000, 500),
        "Entertainment": (200, 5000, 700),
        "Travel": (1000, 50000, 8000),
        "Healthcare": (300, 30000, 2000),
        "Education": (500, 50000, 10000),
        "Fuel": (200, 2500, 1000),
        "Subscriptions": (50, 999, 250),
        "Bill Payments": (500, 12000, 2000)
    }
    low, high, mode = amounts.get(category, (50, 1000, 200))
    # Use a triangular distribution to simulate mode
    return round(random.triangular(low, high, mode), 2)

def main():
    """Main function to generate user transactions."""
    # --- Setup and Seeding ---
    print("Starting transaction generation...")
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    fake = Faker('en_IN')
    Faker.seed(RANDOM_SEED)

    # --- Date Calculation ---
    start_date, end_date = get_date_range(END_DATE, NUM_DAYS)
    print(f"Generating data from {start_date.strftime('%Y-%m-%d')}" 
          f" to {end_date.strftime('%Y-%m-%d')}.")
    date_range = [start_date + timedelta(days=x) for x in range(NUM_DAYS)]

    # --- User Data Loading and Validation ---
    user_path = Path(USER_DATA_PATH)
    if not user_path.exists():
        raise FileNotFoundError(f"User data file not found at: {USER_DATA_PATH}")
    
    users_df = pd.read_csv(user_path)
    if "user_id" not in users_df.columns:
        raise ValueError("'user_id' column not found in user.csv.")
    
    user_ids = users_df["user_id"].unique()
    if len(user_ids) != 10000:
        print(f"Warning: Expected 10,000 unique users, but found {len(user_ids)}.")
    
    print(f"Loaded {len(user_ids)} unique users.")

    # --- Initialize Balances ---
    user_balances = {uid: random.uniform(2000, 250000) for uid in user_ids}
    
    # --- Transaction Generation (in chunks) ---
    output_path = Path(OUTPUT_PATH)
    is_first_chunk = True
    total_transactions = 0

    merchant_categories = ["Groceries","Transport","Online Shopping","Utilities","Dining","Entertainment","Travel","Healthcare","Education","Fuel","Subscriptions","Bill Payments"]
    payment_methods = ["UPI", "Credit Card", "Debit Card", "Wallet", "NetBanking", "Cash"]
    
    for current_date in date_range:
        start_time_day = time.time()
        daily_transactions = []
        
        for user_id in user_ids:
            num_transactions = random.randint(AVG_TXNS_PER_USER[0], AVG_TXNS_PER_USER[1])
            if random.random() < 0.1: # Some users have zero transactions on some days
                num_transactions = 0
            elif random.random() < 0.15: # Some have more
                num_transactions = random.randint(6, 8)

            for _ in range(num_transactions):
                merchant_category = random.choices(merchant_categories, weights=[0.2, 0.15, 0.15, 0.1, 0.1, 0.08, 0.05, 0.05, 0.02, 0.05, 0.03, 0.02], k=1)[0]
                
                # Cluster bill payments on specific dates
                day = current_date.day
                if merchant_category in ["Utilities", "Bill Payments", "Subscriptions"]:
                    if not ((1 <= day <= 10) or (25 <= day <= 31)):
                        if random.random() > 0.2: # 80% chance to skip if not a due date
                            continue

                transaction_status = random.choices(["Success", "Pending", "Failed"], weights=[0.94, 0.03, 0.03], k=1)[0]
                transaction_amount = get_transaction_amount(merchant_category)
                transaction_type = "Debit" # Default
                
                # Logic for credit/refund
                if random.random() < 0.05: # 5% chance of being a credit/refund
                    transaction_type = random.choice(["Credit", "Refund"])

                # Update balance
                balance = user_balances[user_id]
                if transaction_status == "Success":
                    if transaction_type == "Debit":
                        balance -= transaction_amount
                    else: # Credit/Refund
                        balance += transaction_amount
                
                # Handle negative balances
                if balance < 0 and random.random() < 0.2: # 20% chance to auto-topup
                    top_up = random.uniform(5000, 50000)
                    balance += top_up
                
                user_balances[user_id] = balance

                daily_transactions.append({
                    "transaction_id": str(uuid.uuid4()),
                    "user_id": user_id,
                    "transaction_date": current_date.strftime("%Y-%m-%d"),
                    "transaction_time": generate_diurnal_time(current_date),
                    "merchant_id": f"M{random.randint(1000000, 9999999)}",
                    "merchant_category": merchant_category,
                    "transaction_amount": transaction_amount,
                    "payment_method": random.choices(payment_methods, weights=[0.4, 0.2, 0.2, 0.1, 0.08, 0.02], k=1)[0],
                    "transaction_type": transaction_type,
                    "transaction_status": transaction_status,
                    "city": fake.city(),
                    "country": "India",
                    "device_channel": random.choices(["Mobile", "Web", "POS"], weights=[0.7, 0.2, 0.1], k=1)[0],
                    "balance_after_transaction": round(balance, 2)
                })

        if daily_transactions:
            chunk_df = pd.DataFrame(daily_transactions)
            
            if is_first_chunk:
                chunk_df.to_csv(output_path, index=False, mode='w', header=True, encoding='utf-8')
                is_first_chunk = False
            else:
                chunk_df.to_csv(output_path, index=False, mode='a', header=False, encoding='utf-8')
            
            total_transactions += len(chunk_df)

        end_time_day = time.time()
        print(f"Processed {current_date.strftime('%Y-%m-%d')}: {len(daily_transactions)} transactions in {end_time_day - start_time_day:.2f}s. Total so far: {total_transactions}")

    # --- Final Validation and Summary ---
    print("\nGeneration complete. Performing final validation...")
    try:
        final_df = pd.read_csv(output_path)
        
        # Assert user_id consistency
        unique_users_in_txns = final_df["user_id"].nunique()
        assert unique_users_in_txns == len(user_ids), "Mismatch in unique user count."
        
        # Assert date range
        min_date = pd.to_datetime(final_df["transaction_date"]).min().date()
        max_date = pd.to_datetime(final_df["transaction_date"]).max().date()
        assert min_date >= start_date and max_date <= end_date, "Transaction dates are out of the expected range."

        # Assert transaction_id uniqueness
        assert final_df["transaction_id"].nunique() == len(final_df), "Duplicate transaction_ids found."

        # Assert positive transaction amounts
        assert (final_df["transaction_amount"] > 0).all(), "Transaction amounts must be positive."

        print("Validation successful.")

        # --- Summary ---
        print("\n--- Summary ---")
        print(f"Total users: {unique_users_in_txns}")
        print(f"Date range: {min_date} to {max_date} ({NUM_DAYS} days)")
        print(f"Total transactions generated: {len(final_df)}")
        
        print("\nValue distribution by category (in INR):")
        print(final_df.groupby('merchant_category')['transaction_amount'].sum().round(2).sort_values(ascending=False))
        
        print("\nTransaction count by status:")
        print(final_df['transaction_status'].value_counts())

        print("\n--- Sample Data ---")
        print(final_df.head())

    except Exception as e:
        print(f"An error occurred during final validation: {e}")


    print(f"\nUsage instructions:")
    print(f"python generate_user_transactions.py")
    print(f"Generated {total_transactions} transactions for {len(user_ids)} users across {NUM_DAYS} days.")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
