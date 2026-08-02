"""
generate_sample_data.py
------------------------
Generates data/Train.csv — a stand-in dataset that reproduces the column
schema, category labels, and approximate real-world distributions of the
Kaggle "Customer Segmentation" dataset (vetrirah/customer, AV hackathon),
WITH realistic correlations between age / spending / family size / work
experience so that clustering produces meaningfully differentiated segments
(as it does on the real data).

WHY THIS EXISTS
The real Train.csv requires an authenticated Kaggle download (kaggle.com
sits behind a login wall) which this automated environment cannot reach.
To keep the project fully runnable end-to-end, this script synthesizes a
dataset with identical columns, dtypes, category labels and missing-value
patterns to the published dataset.

TO USE THE REAL DATA INSTEAD
Download Train.csv from https://www.kaggle.com/datasets/vetrirah/customer
and drop it into data/Train.csv, overwriting this file. Every downstream
notebook/script reads data/Train.csv by name, so no other code changes
are required.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 8068  # matches real Train.csv row count


def choice(categories, probs, size):
    return RNG.choice(categories, size=size, p=probs)


def main():
    ids = np.arange(462809, 462809 + N)

    # Latent "life-stage / value" factor drives correlated fields below,
    # mimicking how real customer bases have natural high/low value groups.
    latent = RNG.beta(a=2.0, b=2.0, size=N)  # 0 = young/low-value ... 1 = older/high-value

    gender = choice(["Male", "Female"], [0.54, 0.46], N)

    age = np.clip(18 + latent * 55 + RNG.normal(0, 8, N), 18, 89).astype(int)

    married_prob = np.clip(0.15 + latent * 0.7, 0.05, 0.95)
    ever_married = np.where(RNG.random(N) < married_prob, "Yes", "No").astype(object)
    ever_married[RNG.choice(N, int(N * 0.02), replace=False)] = None

    grad_prob = np.clip(0.35 + latent * 0.4, 0.1, 0.9)
    graduated = np.where(RNG.random(N) < grad_prob, "Yes", "No").astype(object)
    graduated[RNG.choice(N, int(N * 0.02), replace=False)] = None

    professions = ["Artist", "Healthcare", "Entertainment", "Engineer", "Doctor",
                   "Lawyer", "Executive", "Marketing", "Homemaker"]
    prof_probs = np.array([0.31, 0.16, 0.12, 0.10, 0.09, 0.08, 0.06, 0.05, 0.03])
    prof_probs = prof_probs / prof_probs.sum()
    profession = choice(professions, prof_probs, N).astype(object)
    profession[RNG.choice(N, int(N * 0.05), replace=False)] = None

    work_experience = np.clip(
        RNG.poisson(lam=1 + latent * 6, size=N), 0, 14
    ).astype(float)
    work_experience[RNG.choice(N, int(N * 0.10), replace=False)] = np.nan

    # Spending score: strongly driven by latent value factor
    spend_thresh_hi = latent > 0.72
    spend_thresh_avg = (latent > 0.4) & ~spend_thresh_hi
    spending_score = np.where(spend_thresh_hi, "High",
                       np.where(spend_thresh_avg, "Average", "Low"))
    # add noise so it isn't a perfect separator
    flip_idx = RNG.choice(N, int(N * 0.08), replace=False)
    spending_score = spending_score.astype(object)
    spending_score[flip_idx] = choice(["Low", "Average", "High"], [0.62, 0.24, 0.14], len(flip_idx))

    family_size = np.clip(
        RNG.poisson(lam=1.5 + (1 - latent) * 2.5, size=N), 1, 9
    ).astype(float)
    family_size[RNG.choice(N, int(N * 0.04), replace=False)] = np.nan

    var1_cats = [f"Cat_{i}" for i in range(1, 8)]
    var1_probs = np.array([0.05, 0.03, 0.03, 0.15, 0.02, 0.69, 0.03])
    var1_probs = var1_probs / var1_probs.sum()
    var1 = choice(var1_cats, var1_probs, N)

    seg_score = latent + (spending_score == "High") * 0.3 - (spending_score == "Low") * 0.2
    seg_labels = pd.cut(seg_score, bins=[-1, 0.35, 0.55, 0.75, 2],
                         labels=["D", "C", "B", "A"])

    df = pd.DataFrame({
        "ID": ids,
        "Gender": gender,
        "Ever_Married": ever_married,
        "Age": age,
        "Graduated": graduated,
        "Profession": profession,
        "Work_Experience": work_experience,
        "Spending_Score": spending_score,
        "Family_Size": family_size,
        "Var_1": var1,
        "Segmentation": seg_labels.astype(object),
    })

    df.to_csv("data/Train.csv", index=False)
    print(f"Wrote data/Train.csv with {len(df)} rows, {df.shape[1]} columns")
    print(df.isna().mean().round(3))
    print(df.groupby("Spending_Score")[["Age", "Family_Size", "Work_Experience"]].mean().round(1))


if __name__ == "__main__":
    main()
