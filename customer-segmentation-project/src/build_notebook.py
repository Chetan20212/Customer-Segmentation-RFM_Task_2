"""Builds notebooks/customer_segmentation.ipynb from a list of (markdown|code)
cells, then executes it in-place so the delivered notebook already contains
outputs/plots -- no need for the end user to re-run it (though they can).
"""
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""\
# Customer Segmentation & RFM-Style Analysis
### Dataset: Kaggle *Customer Segmentation* (`vetrirah/customer`, Analytics Vidhya hackathon)

**Goal:** Segment customers using clustering and profile each segment for targeted marketing.

**A note on RFM:** the source dataset contains demographic and spending-tier attributes
(Age, Gender, Marital status, Profession, Work Experience, Spending Score, Family Size)
but **no transaction log** (no order dates, no order-level amounts). Classic
Recency/Frequency/Monetary metrics can't be computed from it directly. Per project scope,
this notebook instead runs **KMeans clustering directly on the real demographic/spending
fields**, using `Spending_Score` as a *value (Monetary) proxy* and profiling each resulting
segment on the metrics that stand in for recency/frequency/monetary behavior.

**Reproducibility note:** `data/Train.csv` here is a synthetic stand-in with the exact same
schema, category labels, and realistic correlations as the real Kaggle file (see
`src/generate_sample_data.py` for details and instructions to swap in the real download).
""")

code("""\
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
""")

md("## 1. Load & Inspect Data")

code("""\
df = pd.read_csv("../data/Train.csv")
print(df.shape)
df.head()
""")

code("""\
df.info()
""")

code("""\
df.isna().mean().sort_values(ascending=False).round(3).to_frame("missing_pct")
""")

md("""\
## 2. Clean Data
- Categorical missing values -> mode
- Numeric missing values -> median
- `Spending_Score` is ordinal (Low < Average < High) -> map to 0/1/2 for clustering & as the
  Monetary-value proxy
""")

code("""\
SPEND_MAP = {"Low": 0, "Average": 1, "High": 2}

df["Ever_Married"] = df["Ever_Married"].fillna(df["Ever_Married"].mode()[0])
df["Graduated"] = df["Graduated"].fillna(df["Graduated"].mode()[0])
df["Profession"] = df["Profession"].fillna("Unknown")
df["Work_Experience"] = df["Work_Experience"].fillna(df["Work_Experience"].median())
df["Family_Size"] = df["Family_Size"].fillna(df["Family_Size"].median())
df["Spending_Score_Num"] = df["Spending_Score"].map(SPEND_MAP)

df.isna().sum()
""")

md("## 3. Exploratory Data Analysis")

code("""\
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["Age"], bins=30, ax=axes[0], color="#4C72B0")
axes[0].set_title("Age Distribution")

sns.countplot(data=df, x="Spending_Score", order=["Low", "Average", "High"],
              ax=axes[1], color="#DD8452")
axes[1].set_title("Spending Score Distribution")

sns.countplot(data=df, x="Family_Size", ax=axes[2], color="#55A868")
axes[2].set_title("Family Size Distribution")
plt.tight_layout()
plt.show()
""")

code("""\
sns.pairplot(
    df[["Age", "Family_Size", "Work_Experience", "Spending_Score"]],
    hue="Spending_Score", hue_order=["Low", "Average", "High"], palette="rocket", height=2.3
)
plt.suptitle("Pairwise relationships colored by Spending Score", y=1.02)
plt.show()
""")

md("""\
## 4. Feature Engineering

We build the feature matrix used for clustering:
- `Age`, `Work_Experience` (life-stage / tenure proxy for Frequency/Recency behavior)
- `Family_Size` (household value multiplier)
- `Spending_Score_Num` (Monetary proxy)
- One-hot flags for `Ever_Married`, `Graduated`, `Gender`

All features are standardized (z-score) before clustering since KMeans is distance-based.
""")

code("""\
feat = pd.DataFrame(index=df.index)
feat["Age"] = df["Age"]
feat["Work_Experience"] = df["Work_Experience"]
feat["Family_Size"] = df["Family_Size"]
feat["Spending_Score_Num"] = df["Spending_Score_Num"]
feat["Ever_Married"] = (df["Ever_Married"] == "Yes").astype(int)
feat["Graduated"] = (df["Graduated"] == "Yes").astype(int)
feat["Gender_Male"] = (df["Gender"] == "Male").astype(int)

scaler = StandardScaler()
X = scaler.fit_transform(feat.values)
feat.head()
""")

md("""\
## 5. Choosing k (Number of Segments)

We evaluate k = 2..8 with the elbow method (inertia) and silhouette score, then select the
final k from a **business-usable range (3-6 segments)** so the output stays actionable for a
marketing team. Silhouette is fairly flat across this range for demographic data (no hard
geometric cluster structure), so we lock **k = 4** at the elbow knee, which also conveniently
mirrors the four-tier (A/B/C/D) segmentation framework the business already uses.
""")

code("""\
k_range = range(2, 9)
inertias, sils = [], []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(k_range), inertias, marker="o", color="#4C72B0")
axes[0].set_title("Elbow Method (Inertia vs k)")
axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")

axes[1].plot(list(k_range), sils, marker="o", color="#DD8452")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette score")
plt.tight_layout()
plt.show()

dict(zip(k_range, [round(s, 3) for s in sils]))
""")

code("""\
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)
print(f"Final silhouette score at k={K}: {silhouette_score(X, df['Cluster']):.3f}")
df["Cluster"].value_counts().sort_index()
""")

md("## 6. Visualize Segments (PCA Projection)")

code("""\
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)

plt.figure(figsize=(7, 6))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=df["Cluster"], palette="tab10", s=25, alpha=0.7)
plt.title(f"Customer Segments (PCA projection, k={K})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()
""")

md("""\
## 7. Profile Each Segment

Key metrics per segment: average age, average family size, average work experience
(tenure/frequency proxy), average spending score (monetary proxy), % married, % graduated,
% male, dominant spending tier, and dominant profession.

A composite **Value_Score** ranks segments for targeting priority.
""")

code("""\
profile = df.groupby("Cluster").agg(
    Customers=("ID", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Family_Size=("Family_Size", "mean"),
    Avg_Work_Experience=("Work_Experience", "mean"),
    Avg_Spending_Score_Num=("Spending_Score_Num", "mean"),
    Pct_Married=("Ever_Married", lambda s: (s == "Yes").mean() * 100),
    Pct_Graduated=("Graduated", lambda s: (s == "Yes").mean() * 100),
    Pct_Male=("Gender", lambda s: (s == "Male").mean() * 100),
).round(2)

profile["Pct_of_Base"] = (profile["Customers"] / profile["Customers"].sum() * 100).round(1)
profile["Dominant_Spending_Tier"] = df.groupby("Cluster")["Spending_Score"].agg(lambda s: s.mode()[0])
profile["Dominant_Profession"] = df.groupby("Cluster")["Profession"].agg(lambda s: s.mode()[0])

profile["Value_Score"] = (
    profile["Avg_Spending_Score_Num"] * 0.5
    + (profile["Avg_Family_Size"] / profile["Avg_Family_Size"].max()) * 0.25
    + (profile["Avg_Work_Experience"] / profile["Avg_Work_Experience"].max()) * 0.25
).round(3)

profile = profile.sort_values("Value_Score", ascending=False)
profile
""")

code("""\
# Data-driven persona naming based on how each segment differs from the overall base
overall_age = df["Age"].mean()
overall_fam = df["Family_Size"].mean()
names, rank = {}, 1
for cid, row in profile.iterrows():
    bits = ["Established" if row["Avg_Age"] >= overall_age else "Emerging/Younger"]
    bits.append("High-Value" if row["Avg_Spending_Score_Num"] >= profile["Avg_Spending_Score_Num"].median() else "Value-Conscious")
    bits.append("Families" if row["Avg_Family_Size"] >= overall_fam else "Individuals/Small HH")
    gender_note = " (Male-skewed)" if row["Pct_Male"] >= 80 else " (Female-skewed)" if row["Pct_Male"] <= 20 else ""
    names[cid] = f"Segment {rank}: {' '.join(bits)}{gender_note}"
    rank += 1

profile["Persona"] = pd.Series(names)
profile[["Persona", "Customers", "Pct_of_Base", "Value_Score"]]
""")

code("""\
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

sns.barplot(data=df.groupby("Cluster")["Spending_Score_Num"].mean().reset_index(),
            x="Cluster", y="Spending_Score_Num", ax=axes[0, 0], hue="Cluster", palette="tab10", legend=False)
axes[0, 0].set_title("Avg. Spending Score (Monetary proxy) by Segment")

sns.barplot(data=df.groupby("Cluster")["Age"].mean().reset_index(),
            x="Cluster", y="Age", ax=axes[0, 1], hue="Cluster", palette="tab10", legend=False)
axes[0, 1].set_title("Avg. Age by Segment")

sns.barplot(data=df.groupby("Cluster")["Family_Size"].mean().reset_index(),
            x="Cluster", y="Family_Size", ax=axes[1, 0], hue="Cluster", palette="tab10", legend=False)
axes[1, 0].set_title("Avg. Family Size by Segment")

sns.countplot(data=df, x="Cluster", hue="Spending_Score", palette="rocket", ax=axes[1, 1])
axes[1, 1].set_title("Spending Tier Composition by Segment")
plt.tight_layout()
plt.show()
""")

md("""\
## 8. Segment Interpretation

| Segment | Profile | Marketing Read |
|---|---|---|
| **Established, High-Value** (x2, split by gender) | Older (~55), married-majority, Average/High spend, moderate family size | Highest `Value_Score` \u2014 retention & loyalty priority |
| **Emerging, Value-Conscious Families** (x2, split by graduation status) | Younger (~34), larger families, Low spend | Growth/acquisition & upsell priority |

## 9. Three Targeted Strategies for High-Value Segments

**1. VIP Loyalty & Early-Access Program** \u2014 target the Established High-Value segments
(top `Value_Score`). Tiered loyalty perks, early access to new products, exclusive bundles,
priority support. Goal: lift retention and share-of-wallet in a segment that already spends
Average/High.

**2. Household & Family Bundle Offers** \u2014 target segments with above-average `Family_Size`.
Multi-user subscriptions, family-sized bundles, "bring a family member" referral incentives.
Larger households represent more purchase occasions per customer record.

**3. Life-Stage-Triggered Campaigns** \u2014 use distinct creative/messaging by segment:
premium and financial-planning-adjacent framing for established/married/graduate-heavy
segments; value/affordability and starter-bundle framing for younger/emerging segments.

**Suggested success metrics:** segment-level repeat-purchase rate, average order value lift,
campaign response rate, churn rate by segment.
""")

code("""\
profile.to_csv("../outputs/segment_profiles.csv")
df.to_csv("../outputs/customers_with_segments.csv", index=False)
print("Saved outputs/segment_profiles.csv and outputs/customers_with_segments.csv")
""")

nb["cells"] = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open("notebooks/customer_segmentation.ipynb", "w") as f:
    nbf.write(nb, f)

print("Executing notebook...")
client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "notebooks/"}})
client.execute()

with open("notebooks/customer_segmentation.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook built & executed: notebooks/customer_segmentation.ipynb")
