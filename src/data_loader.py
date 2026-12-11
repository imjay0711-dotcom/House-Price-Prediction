import pandas as pd
from sklearn.datasets import fetch_california_housing

#step 1: Load the dataset
housing = fetch_california_housing(as_frame=True)

#Step 2: Convert dataset into a DataFrame
df = housing.frame

#Step 3: Display first five rows
print("\nFirst five rows:")
print(df.head())

#Step 4: Display dataset dimensions
print("\nDataset shape:")
print(df.shape)

#Step 5:Display column names
print("\nColumn names:")
print(df.columns)

#step 6: Display dataset information
print("\nDataset information:")
print(df.info())

#step 6: Statistical summary
print("\nStatistical information:")
print(df.describe())

#step 7: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

#Step 9: Check duplicate rows
print("\nDuplicate row:")
print(df.duplicated().sum())

print(housing.data.head())
print(housing.target.head())
print(housing.feature_names)
print(housing.target_names)
print(housing.DESCR[:1500])