import argparse
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.audio import load_audio, extract_features
from src.data import ROOT, DATA, CAUSES
from src.split import make_split
from src.model import get_models


parser = argparse.ArgumentParser()

parser.add_argument(
    "task",
    choices=["causes", "detection"]
)

parser.add_argument(
    "--final",
    action="store_true"
)

args = parser.parse_args()

task = args.task

df = pd.read_csv(
    DATA / f"{task}.csv",
    keep_default_na=False
)

labels = (
    sorted(CAUSES)
    if task == "causes"
    else ["cry", "other"]
)

if set(df["label"]) != set(labels):

    raise ValueError(
        "Des classes sont manquantes"
    )

train, val, test = make_split(
    df,
    task
)

output = ROOT / "outputs" / task

output.mkdir(
    parents=True,
    exist_ok=True
)

split_df = df.copy()

split_df["split"] = "train"
split_df.loc[val, "split"] = "validation"
split_df.loc[test, "split"] = "test"

split_path = output / "splits.csv"

if args.final:

    if (output / "metrics_test.csv").exists():

        raise SystemExit(
            "Test final déjà effectué"
        )

    if not split_path.exists():

        raise SystemExit(
            "Exécuter d'abord la validation"
        )

    previous = pd.read_csv(
        split_path,
        keep_default_na=False
    )

    columns = [
        "path",
        "sha256",
        "label",
        "split"
    ]

    pd.testing.assert_frame_equal(
        previous[columns],
        split_df[columns]
    )

split_df.to_csv(
    split_path,
    index=False
)

print("Train :", len(train))
print("Validation :", len(val))
print("Test :", len(test))

# Extraire les caractéristiques
# Le test reste réservé jusqu'au J2

indices = (
    np.concatenate([train, val, test])
    if args.final
    else np.concatenate([train, val])
)

features = {}

for index in indices:

    path = ROOT / df.iloc[index]["path"]

    audio, sr = load_audio(path)

    features[index] = extract_features(
        audio,
        sr
    )

    print(
        f"Extraction : {path.name}"
    )


def get_X(indices):

    return np.array([
        features[i]
        for i in indices
    ])


y = df["label"].to_numpy()

X_train = get_X(train)
X_val = get_X(val)

y_train = y[train]
y_val = y[val]

models = get_models()

results = []

# Entraînement et validation

for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_val
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

validation = pd.DataFrame(results)

validation.to_csv(
    output / "metrics_val.csv",
    index=False
)

print("\nRésultats validation :")

print(
    validation.to_string(index=False)
)

best = validation.sort_values(
    "macro_f1",
    ascending=False,
    kind="stable"
).iloc[0]["model"]

print("\nModèle sélectionné :", best)

# Arrêter pendant le J1

if not args.final:

    raise SystemExit(0)

# J2 : évaluation finale

dev = np.concatenate([
    train,
    val
])

X_dev = get_X(dev)
y_dev = y[dev]

X_test = get_X(test)
y_test = y[test]

final_results = []

for name, model in get_models().items():

    model.fit(
        X_dev,
        y_dev
    )

    predictions = model.predict(
        X_test
    )

    final_results.append({

        "model": name,

        "accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "macro_f1": f1_score(
            y_test,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )
    })

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        output / f"report_{name}.csv"
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    ).to_csv(
        output / f"confusion_{name}.csv"
    )

    errors = df.iloc[test].copy()

    errors["prediction"] = predictions

    errors = errors[
        errors["label"] != errors["prediction"]
    ]

    errors.to_csv(
        output / f"errors_{name}.csv",
        index=False
    )

    # Sauvegarder seulement le modèle
    # choisi sur validation

    if name == best:

        joblib.dump(
            model,
            output / "model.joblib"
        )

        review = errors.sample(
            n=min(15, len(errors)),
            random_state=42
        )

        review["observation"] = ""
        review["cause_plausible"] = ""

        review.to_csv(
            output / "errors_review.csv",
            index=False
        )

results = pd.DataFrame(final_results)

results.to_csv(
    output / "metrics_test.csv",
    index=False
)

configuration = {
    "selected_model": best,
    "seed": 42,
    "sample_rate": 16000,
    "features": 30,
    "selection_metric": "macro_f1_validation"
}

(output / "config.json").write_text(
    json.dumps(configuration, indent=4)
)

print("\nRésultats du test final :")

print(
    results.to_string(index=False)
)