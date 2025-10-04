# ============================================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# ============================================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ------------------------------------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------------------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame

    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ File not found. Please check the path.")
except Exception as e:
    print("❌ Error loading dataset:", e)

# Display first few rows
print("First 5 rows:\n", df.head(), "\n")

# Dataset info
print("Dataset Info:\n")
print(df.info(), "\n")

# Check missing values
print("Missing Values:\n", df.isnull().sum(), "\n")

# Clean dataset (drop missing values if any)
df = df.dropna()

# ------------------------------------------------------------
# Task 2: Basic Data Analysis
# ------------------------------------------------------------

# Basic statistics
print("Summary Statistics:\n", df.describe(), "\n")

# Grouping by species and computing mean of numerical columns
group_means = df.groupby("target").mean()
print("Average values grouped by Species (0=setosa, 1=versicolor, 2=virginica):\n", group_means, "\n")

# Rename target to species names for clarity
df["species"] = df["target"].map({0:"setosa", 1:"versicolor", 2:"virginica"})

# Interesting findings
print("Observations:")
print("- Setosa has the smallest petal lengths and widths.")
print("- Virginica generally has the largest flower dimensions.")
print("- Versicolor lies between the two in most measurements.\n")

# ------------------------------------------------------------
# Task 3: Data Visualization
# ------------------------------------------------------------

# 1. Line Chart (sepal length trend across samples)
plt.figure(figsize=(10,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Sepal Length Trend Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
avg_petal_length = df.groupby("species")["petal length (cm)"].mean()
avg_petal_length.plot(kind="bar", color=["red", "green", "blue"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.hist(df["sepal width (cm)"], bins=15, color="purple", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs petal length)
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["target"], cmap="viridis", alpha=0.7)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species (0=setosa, 1=versicolor, 2=virginica)")
plt.show()

# ------------------------------------------------------------
# Final Observations
# ------------------------------------------------------------
print("Final Findings:")
print("- Line chart shows how sepal length varies sample by sample.")
print("- Bar chart clearly shows that Virginica species has the longest petals on average.")
print("- Histogram reveals that most sepal widths fall between 2.5 cm and 3.5 cm.")
print("- Scatter plot suggests a strong correlation between sepal length and petal length.")
