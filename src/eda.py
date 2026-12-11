
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.datasets import fetch_california_housing

# Project root directory
OUTPUT_DIR = Path(__file__).resolve().parent.parent

# Load dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# Display basic information
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 1. Feature Distribution Histograms
df.hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution of California Housing Features")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "hist.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 2. Boxplot - Outlier Analysis
plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df[[
        "MedInc", "HouseAge", "AveRooms",
        "AveBedrms", "Population", "AveOccup"
    ]]
)

plt.title("Boxplot of California Housing Features")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "boxplot.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 3. Correlation Heatmap
correlation_matrix = df.corr(numeric_only=True)

print("\nCorrelation Matrix:")
print(correlation_matrix)

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - California Housing")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 4. Median Income vs Median House Value
plt.figure(figsize=(10, 6))

plt.scatter(
    df["MedInc"],
    df["MedHouseVal"],
    alpha=0.3
)

plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Median Income vs Median House Value")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "scatter.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\nAll EDA graphs saved successfully!")
