import pandas as pd

# Load the datasets
drop1 = pd.read_csv("data/drop-1/listings.csv")
drop2 = pd.read_csv("data/drop-2/listings.csv")
landmarks = pd.read_csv("data/landmarks.csv")

# 1. Dataset dimensions
print("\n--- DATASET DIMENSIONS ---")
print("Drop 1:", drop1.shape)
print("Drop 2:", drop2.shape)
print("Landmarks:", landmarks.shape)

# 2. First five rows
print("\n--- FIRST FIVE ROWS ---")
print(drop1.head())

# 3. Column types
print("\n--- DATA TYPES ---")
print(drop1.dtypes)

# 4. Missing values
print("\n--- MISSING VALUES ---")
missing = drop1.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

# 5. Duplicates
print("\n--- DUPLICATES ---")
print("Exact duplicates:", drop1.duplicated().sum())
print("Repeated listings:", drop1["listing_key"].duplicated().sum())

# 6. Numerical statistics
print("\n--- NUMERICAL STATISTICS ---")
print(drop1.describe().T.round(2))

# 7. Categorical values
print("\n--- ROOM TYPES ---")
print(drop1["room"].value_counts())

print("\n--- PROPERTY TYPES ---")
print(drop1["property"].value_counts())

# 8. Target variable
print("\n--- NIGHTLY PRICE ---")
print(drop1["nightly_price"].describe().round(2))

# 9. Compare listing identifiers
print("\n--- NEW LISTINGS IN DROP 2 ---")
new_listings = set(drop2["listing_key"].dropna()) - set(
    drop1["listing_key"].dropna()
)
print("New unique listings:", len(new_listings))

# 10. Landmarks
print("\n--- LANDMARKS ---")
print(landmarks)