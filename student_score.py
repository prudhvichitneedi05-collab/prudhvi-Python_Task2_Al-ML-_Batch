import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("student_scores.csv")

print("First 5 Rows")
print(df.head())

print("\nColumns")
print(df.columns)

print("\nMissing Values")
print(df.isnull().sum())

# Convert numeric columns
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["math_score"] = pd.to_numeric(df["math_score"], errors="coerce")
df["science_score"] = pd.to_numeric(df["science_score"], errors="coerce")
df["attendance"] = pd.to_numeric(df["attendance"], errors="coerce")

# Remove outliers
df.loc[df["math_score"] > 100, "math_score"] = np.nan
df.loc[df["science_score"] > 100, "science_score"] = np.nan
df.loc[df["attendance"] > 100, "attendance"] = np.nan

# Fill missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Convert date column
df["exam_date"] = pd.to_datetime(df["exam_date"], errors="coerce")

# Remove duplicates
df.drop_duplicates(inplace=True)

# NumPy operations
math_scores = df["math_score"].to_numpy()

print("\nMean:", np.mean(math_scores))
print("Median:", np.median(math_scores))
print("Maximum:", np.max(math_scores))
print("Minimum:", np.min(math_scores))

# Normalize scores
normalized = (
    (math_scores - np.min(math_scores))
    / (np.max(math_scores) - np.min(math_scores))
)

print("\nNormalized Scores")
print(normalized)

# Average score
df["average_score"] = (
    df["math_score"] + df["science_score"]
) / 2

# Top 5 students
top5 = df.sort_values(
    by="average_score",
    ascending=False
).head(5)

print("\nTop 5 Students")
print(top5[["name", "average_score"]])

# Correlation
correlation = df["attendance"].corr(
    df["average_score"]
)

print("\nCorrelation")
print(correlation)

# Group by gender
grouped = df.groupby("gender")[
    "average_score"
].mean()

print("\nAverage Marks by Gender")
print(grouped)
