# Written by Vince Michael Javier Samson
# SID - 696742

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("private_dataset.csv")

sns.set_theme(style="whitegrid", palette="Set2")
persons = ["Ethan", "Japo", "Noel", "Rajan", "Vince", "Allen"]
order = [p for p in persons if p in df["person_id"].unique()]

cols = ["sleep_duration", "caffeine_intake", "physical_activity",
        "screen_time", "sleep_quality"]

for col in cols:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=df, x="person_id", y=col, order=order,
        ax=ax, palette="Set2", width=0.6,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "black",
                   "markeredgecolor": "black", "markersize": 6},
    )
    sns.stripplot(
        data=df, x="person_id", y=col, order=order,
        ax=ax, color="black", size=4, alpha=0.6, jitter=True,
    )
    ax.set_title(f"Distribution of {col} by Person", fontsize=13, weight="bold")
    ax.set_xlabel("person_id")
    ax.set_ylabel(col)
    plt.tight_layout()
    plt.savefig(f"dist_{col}.png", dpi=150)
    plt.show()

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i, col in enumerate(cols):
    sns.boxplot(
        data=df, x="person_id", y=col, order=order,
        ax=axes[i], palette="Set2", width=0.6, showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "black", "markersize": 5},
    )
    axes[i].set_title(col, fontsize=12, weight="bold")
    axes[i].set_xlabel("person_id")
    axes[i].tick_params(axis="x", rotation=30)

axes[5].axis("off")

plt.suptitle("Sleep Dataset — Per-Person Distributions (day_ID 1–15)",
             fontsize=15, weight="bold")
plt.tight_layout()
plt.savefig("dist_all_combined.png", dpi=150)
plt.show()

summary = df.groupby("person_id")[cols].agg(["mean", "std", "min", "max"]).round(2)
print(summary)
summary.to_csv("per_person_summary.csv")
print("\nSaved: dist_<column>.png (6 files), dist_all_combined.png, per_person_summary.csv")