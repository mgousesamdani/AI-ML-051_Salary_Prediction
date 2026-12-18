
import pandas as pd
import numpy as np
import re
import os

# Dataset path
DATA_PATH = "dataset/glassdoor_data.csv"

# Output path
OUTPUT_PATH = "dataset/processed_salary_data.csv"


def parse_salary(salary):
    """
    Extract minimum and maximum salary from salary strings.
    Example: $100K-$150K -> 100, 150
    """
    if not isinstance(salary, str):
        return np.nan, np.nan, np.nan

    salary = salary.replace("(Glassdoor est.)", "")
    salary = salary.replace("Per Hour", "")
    salary = salary.replace("Employer est.", "")
    
    matches = re.findall(r"\$(\d+\.?\d*)\s*K?", salary)

    if len(matches) >= 2:
        min_salary = float(matches[0])
        max_salary = float(matches[1])

        # Convert hourly salary to annual salary
        if "Per Hour" in salary:
            min_salary *= 2080 / 1000
            max_salary *= 2080 / 1000

        avg_salary = (min_salary + max_salary) / 2

        return min_salary, max_salary, avg_salary

    return np.nan, np.nan, np.nan


def simplify_job_title(title):
    """
    Simplify job titles into 4 categories.
    """
    title = str(title).lower()

    if "data scientist" in title:
        return "data scientist"

    elif "data engineer" in title:
        return "data engineer"

    elif "data analyst" in title:
        return "data analyst"

    else:
        return "other"


def preprocess_data():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Original Shape:", df.shape)

    # Remove unnecessary columns
    df.drop(
        columns=["Unnamed: 0", "index"],
        errors="ignore",
        inplace=True
    )

    # Salary parsing
    print("Parsing salary strings...")

    salary_values = df["Salary Estimate"].apply(parse_salary)

    df["min_salary"] = salary_values.apply(lambda x: x[0])
    df["max_salary"] = salary_values.apply(lambda x: x[1])
    df["avg_salary"] = salary_values.apply(lambda x: x[2])

    # Remove missing salary and rating
    df.dropna(
        subset=["avg_salary", "Rating"],
        inplace=True
    )

    # Remove invalid rating
    df = df[df["Rating"] > 0]

    # Description length
    df["desc_len"] = df["Job Description"].astype(str).apply(len)

    # Job title simplification
    df["job_simp"] = df["Job Title"].apply(simplify_job_title)

    # Skill indicators
    df["Python_yn"] = df["Job Description"].str.contains(
        "python", case=False, na=False
    ).astype(int)

    df["Spark"] = df["Job Description"].str.contains(
        "spark", case=False, na=False
    ).astype(int)

    df["AWS"] = df["Job Description"].str.contains(
        "aws|amazon web services", case=False, na=False
    ).astype(int)

    df["Excel"] = df["Job Description"].str.contains(
        "excel", case=False, na=False
    ).astype(int)

    # Extract state from location
    df["Location"] = df["Location"].astype(str)

    df["State"] = df["Location"].apply(
        lambda x: x.split(",")[-1].strip()
    )

    # Company size cleanup
    df["Size"] = df["Size"].replace("-1", "Unknown")

    # IQR outlier removal
    Q1 = df["avg_salary"].quantile(0.25)
    Q3 = df["avg_salary"].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[
        (df["avg_salary"] >= lower_bound) &
        (df["avg_salary"] <= upper_bound)
    ]

    # Save processed dataset
    os.makedirs("dataset", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\n========== PREPROCESSING COMPLETE ==========")
    print("Final Shape:", df.shape)
    print("Salary Range:", df["avg_salary"].min(), "-", df["avg_salary"].max())
    print("Average Salary:", round(df["avg_salary"].mean(), 2))
    print("Output File:", OUTPUT_PATH)

    print("\nJob Categories:")
    print(df["job_simp"].value_counts())

    print("\nSkill Statistics:")
    print(df[["Python_yn", "Spark", "AWS", "Excel"]].sum())


if __name__ == "__main__":
    preprocess_data()
