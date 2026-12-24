import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "task",
    choices=["causes", "detection"]
)

args = parser.parse_args()

df = pd.read_csv(
    ROOT / "data" / f"{args.task}.csv"
)

print("Dimensions :", df.shape)

print("\nValeurs manquantes :")
print(df.isna().sum())

print("\nDistribution des classes :")
print(df["label"].value_counts())

print("\nStatistiques des durées :")
print(df["duration"].describe())

print("\nÉnergie acoustique :")
print(df["rms"].describe())

output = ROOT / "outputs" / args.task

output.mkdir(
    parents=True,
    exist_ok=True
)

df["label"].value_counts().plot(
    kind="bar",
    color="teal",
    title="Distribution des classes"
)

plt.xlabel("Classe")
plt.ylabel("Nombre de fichiers")
plt.tight_layout()

plt.savefig(
    output / "distribution.png"
)

plt.show()