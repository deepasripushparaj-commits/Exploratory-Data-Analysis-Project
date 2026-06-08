import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

print("Current Working Directory:")
print(os.getcwd())

# Load Dataset
df = pd.read_csv(r"D:\Document\Thiranex\EDAProject\dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# Correlation Analysis
scores = df[['math score', 'reading score', 'writing score']]
correlation = scores.corr()

print("\nCorrelation Matrix")
print(correlation)


# Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(correlation, annot=True, cmap='Blues')
plt.title("Correlation Between Scores")
plt.savefig(r"D:\Document\Thiranex\EDAProject\correlation_heatmap.png")
plt.show()

# Score Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['math score'], bins=15, kde=True)
plt.title("Math Score Distribution")
plt.savefig(r"D:\Document\Thiranex\EDAProject\math_score_distribution.png")
plt.show()

# Box Plot
plt.figure(figsize=(8,5))
sns.boxplot(data=scores)
plt.title("Score Comparison")
plt.savefig(r"D:\Document\Thiranex\EDAProject\score_boxplot.png")
plt.show()

print("EDA Completed Successfully")