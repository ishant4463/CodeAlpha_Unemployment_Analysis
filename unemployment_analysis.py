import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
data_path = Path(__file__).with_name("unemployment.csv")
df = pd.read_csv(data_path)

# Clean column names (remove extra spaces)
df.columns = df.columns.str.strip()

print("\n----- FIRST FIVE RECORDS -----")
print(df.head())

print("\n----- COLUMN NAMES -----")
print(df.columns.tolist())

print("\n----- DATASET INFO -----")
print(df.info())

print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

# ----- DATA CLEANING & PREPARATION -----

# Convert Date column to datetime format
df["Date"] = pd.to_datetime(df["Date"].str.strip(), dayfirst=True)

# Rename columns for easy access
df = df.rename(columns={
    "Region": "State",
    "Region.1": "Zone",
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate"
})

# Extract Month column
df["Month"] = df["Date"].dt.month_name()
df["Month_Num"] = df["Date"].dt.month

print("\n----- STATISTICAL SUMMARY -----")
print(df[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].describe())

# ----- COVID-19 IMPACT ANALYSIS (Pre-Lockdown vs Lockdown/Post-Lockdown) -----
# Lockdown started in late March 2020 (So Jan-Mar = Pre-COVID peak, Apr-May = Peak Lockdown)
pre_lockdown = df[df["Date"] <= "2020-03-31"]["Unemployment_Rate"].mean()
during_lockdown = df[(df["Date"] >= "2020-04-01") & (df["Date"] <= "2020-06-30")]["Unemployment_Rate"].mean()
post_peak = df[df["Date"] >= "2020-07-01"]["Unemployment_Rate"].mean()

print("\n----- COVID-19 IMPACT SUMMARY -----")
print(f"Pre-Lockdown Avg Unemployment (Jan-Mar 2020): {pre_lockdown:.2f}%")
print(f"During Lockdown Avg Unemployment (Apr-Jun 2020): {during_lockdown:.2f}%")
print(f"Post-Peak Avg Unemployment (Jul-Oct 2020): {post_peak:.2f}%")

# ----- DATA VISUALIZATION -----
# Ensure output folder exists
import os
os.makedirs("output", exist_ok=True)

# 1. Monthly Unemployment Rate Trend (India Overall)
monthly_trend = df.groupby(["Month_Num", "Month"])["Unemployment_Rate"].mean().reset_index()

plt.figure(figsize=(10, 5))
sns.lineplot(data=monthly_trend, x="Month", y="Unemployment_Rate", marker="o", linewidth=2.5, color="red")
plt.title("India Average Unemployment Rate Trend (2020)")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("output/monthly_unemployment_trend.png")
plt.show()

# 2. Average Unemployment Rate by Zone (Region)
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Zone", y="Unemployment_Rate", hue="Zone", palette="viridis", legend=False)
plt.title("Average Unemployment Rate by Zone (2020)")
plt.xlabel("Zone")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig("output/zone_unemployment.png")
plt.show()

# 3. Top 10 States with Highest Average Unemployment Rate
top_states = df.groupby("State")["Unemployment_Rate"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_states.values, y=top_states.index, hue=top_states.index, palette="magma", legend=False)
plt.title("Top 10 States with Highest Average Unemployment Rate (2020)")
plt.xlabel("Average Unemployment Rate (%)")
plt.ylabel("State")
plt.tight_layout()
plt.savefig("output/top_10_states.png")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(7, 5))
corr_matrix = df[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/correlation_heatmap.png")
plt.show()

print("\nAll 4 graphs saved in 'output/' folder successfully!")