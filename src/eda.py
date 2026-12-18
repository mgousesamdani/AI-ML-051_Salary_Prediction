
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load processed dataset
df = pd.read_csv("dataset/processed_salary_data.csv")

# Create output folder
os.makedirs("outputs/eda", exist_ok=True)

sns.set_theme(style="whitegrid")


# 1. Salary Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["avg_salary"], kde=True, bins=30)
plt.title("Salary Distribution")
plt.xlabel("Average Salary ($K)")
plt.ylabel("Frequency")
plt.savefig("outputs/eda/01_salary_distribution.png")
plt.close()


# 2. Salary by Job Category
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="job_simp", y="avg_salary")
plt.title("Salary by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Average Salary ($K)")
plt.xticks(rotation=20)
plt.savefig("outputs/eda/02_salary_by_job.png")
plt.close()


# 3. Company Rating Distribution
plt.figure(figsize=(10, 6))
sns.histplot(df["Rating"], bins=20, kde=True)
plt.title("Company Rating Distribution")
plt.xlabel("Company Rating")
plt.ylabel("Frequency")
plt.savefig("outputs/eda/03_rating_distribution.png")
plt.close()


# 4. Salary by Company Rating
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="Rating", y="avg_salary")
plt.title("Salary vs Company Rating")
plt.xlabel("Company Rating")
plt.ylabel("Average Salary ($K)")
plt.savefig("outputs/eda/04_salary_vs_rating.png")
plt.close()


# 5. Correlation Heatmap
numeric_cols = [
    "avg_salary", "min_salary", "max_salary",
    "Rating", "desc_len", "Python_yn",
    "Spark", "AWS", "Excel"
]

plt.figure(figsize=(12, 8))
sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.savefig("outputs/eda/05_correlation_heatmap.png")
plt.close()


# 6. Skill Distribution
skills = ["Python_yn", "Spark", "AWS", "Excel"]
skill_counts = df[skills].sum()

plt.figure(figsize=(10, 6))
sns.barplot(x=skill_counts.index, y=skill_counts.values)
plt.title("Required Skills Distribution")
plt.xlabel("Skill")
plt.ylabel("Number of Job Listings")
plt.savefig("outputs/eda/06_skill_distribution.png")
plt.close()


# 7. Salary by Location (Top 10 States)
top_states = df["State"].value_counts().head(10).index
location_data = df[df["State"].isin(top_states)]

plt.figure(figsize=(12, 6))
sns.boxplot(data=location_data, x="State", y="avg_salary")
plt.title("Salary by Top 10 Locations")
plt.xlabel("State")
plt.ylabel("Average Salary ($K)")
plt.xticks(rotation=45)
plt.savefig("outputs/eda/07_salary_by_location.png")
plt.close()


# 8. Salary by Company Size
plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x="Size", y="avg_salary")
plt.title("Salary by Company Size")
plt.xlabel("Company Size")
plt.ylabel("Average Salary ($K)")
plt.xticks(rotation=45)
plt.savefig("outputs/eda/08_salary_by_company_size.png")
plt.close()


print("EDA completed successfully!")
print("8 graphs saved in outputs/eda/")
