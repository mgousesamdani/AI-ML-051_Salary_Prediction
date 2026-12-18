
import pandas as pd
import os

# Dataset path
file_path = "dataset/glassdoor_data.csv"

# Check file exists
if not os.path.exists(file_path):
    print("Dataset file not found! Check the dataset folder.")
else:
    # Load dataset
    df = pd.read_csv(file_path)

    print("\n========== DATASET VERIFICATION ==========")

    # Dataset shape
    print("\nDataset Shape:")
    print(df.shape)

    # Column names
    print("\nColumn Names:")
    print(df.columns.tolist())

    # First 5 rows
    print("\nFirst 5 Records:")
    print(df.head())

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Dataset information
    print("\nDataset Information:")
    df.info()

    print("\nDataset verification completed!")
