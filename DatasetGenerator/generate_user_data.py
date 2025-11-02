import pandas as pd
import numpy as np
from faker import Faker
import random
import os

# 1. change how many users to generate.
NUM_USERS = 10000

def generate_dataset(num_users):
    """
    Generates a synthetic user dataset.

    Args:
        num_users (int): The number of users to generate.

    Returns:
        pandas.DataFrame: A DataFrame containing the synthetic user data.
    """
    fake = Faker('en_IN')
    data = []
    account_types = ['savings', 'credit', 'wallet', 'premium']

    for _ in range(num_users):
        data.append({
            'user_id': fake.uuid4(),
            'age': fake.random_int(min=18, max=65),
            'gender': np.random.choice(['Male', 'Female', 'Other'], p=[0.49, 0.49, 0.02]),
            'city': fake.city(),
            'state': fake.state(),
            'country': 'India',
            'account_type': random.choice(account_types)
        })
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    # 2. Store the data in a pandas DataFrame.
    user_df = generate_dataset(NUM_USERS)

    # 3. Save the DataFrame to a CSV file.

    output_dir = "D:/Code/Projects/Nova Score/DatasetCSV"
    os.makedirs(output_dir, exist_ok=True)
    csv_filename = os.path.join(output_dir, "users.csv")
    user_df.to_csv(csv_filename, index=False)

    print(f"Successfully generated a dataset of {NUM_USERS} users.")
    print(f"Data saved to '{csv_filename}'")
    print("\nFirst 5 rows of the dataset:")
    print(user_df.head())
