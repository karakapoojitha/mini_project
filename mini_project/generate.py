
import pandas as pd
import numpy as np
import os

# Make results reproducible
np.random.seed(42)

# Create data folder if it does not exist
os.makedirs("data", exist_ok=True)

# Number of inventory records
num_records = 100

# Supplier names
suppliers = [
    "ABC Distributors",
    "Global Traders",
    "Fresh Supplies",
    "Metro Wholesale",
    "Prime Enterprises",
    "Sunrise Suppliers",
    "National Products",
    "Reliable Traders"
]

# Generate synthetic inventory data
data = {
    "sku": [f"SKU{i:04d}" for i in range(1, num_records + 1)],

    "product_name": [
        f"Product {i}" for i in range(1, num_records + 1)
    ],

    "supplier": np.random.choice(suppliers, num_records),

    "stock_on_hand": np.random.randint(0, 251, num_records),

    "avg_daily_sales": np.random.randint(1, 26, num_records),

    "lead_time_days": np.random.randint(2, 15, num_records),

    "unit_cost": np.round(
        np.random.uniform(10, 5000, num_records), 2
    )
}

# Convert into DataFrame
df = pd.DataFrame(data)

# Add edge case: zero average daily sales
df.loc[0, "avg_daily_sales"] = 0
df.loc[0, "stock_on_hand"] = 0

# Add edge case: negative stock (data error)
df.loc[1, "stock_on_hand"] = -5

# Save CSV inside data folder
file_path = "data/inventory.csv"

df.to_csv(file_path, index=False)

# Display confirmation
print("======================================")
print(" INVENTORY DATA GENERATED SUCCESSFULLY")
print("======================================")
print(f"File location : {file_path}")
print(f"Total records : {len(df)}")
print("\nFirst 5 records:")
print(df.head())

print("\nDataset columns:")
print(df.columns.tolist())

print("\nData generation completed!")
