import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


parser = argparse.ArgumentParser()

parser.add_argument(
    "task",
    choices=["causes", "detection"]
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

output = ROOT / "outputs" / args.task

metrics = pd.read_csv(
    output / "metrics_test.csv"
)

metrics.set_index("model")[
    ["accuracy", "macro_f1"]
].plot(
    kind="bar",
    color=["steelblue", "teal"],
    title="Comparaison des modèles"
)

plt.ylim(0, 1)
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    output / "model_comparison.png"
)

plt.show()

for name in ["B0", "B1", "B2", "B3"]:

    matrix = pd.read_csv(
        output / f"confusion_{name}.csv",
        index_col=0
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix.to_numpy(),
        display_labels=matrix.columns
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(
        f"Matrice de confusion - {name}"
    )

    plt.tight_layout()

    plt.savefig(
        output / f"confusion_{name}.png"
    )

    plt.show()