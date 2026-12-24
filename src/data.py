import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from src.audio import load_audio
from src.audio import audio_quality


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

CAUSES = [
    "belly_pain",
    "burping",
    "discomfort",
    "hungry",
    "tired"
]


def collect_causes():

    folder = (
        DATA / "donateacry"
        / "donateacry_corpus_cleaned_and_updated_data"
    )

    if not folder.exists():
        raise FileNotFoundError(folder)

    rows = []

    for path in sorted(folder.rglob("*.wav")):

        label = path.parent.name.lower()

        label = label.replace(" ", "_")
        label = label.replace("-", "_")

        if label not in CAUSES:

            tags = {
                "hu": "hungry",
                "bu": "burping",
                "bp": "belly_pain",
                "dc": "discomfort",
                "ti": "tired"
            }

            tag = path.stem.split("-")[-1]

            label = tags.get(tag)

        if label not in CAUSES:
            continue

        group = ""

        match = re.match(
            r"^([0-9a-fA-F-]{36})-",
            path.name
        )

        if match:
            group = match.group(1).lower()

        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "label": label,
            "group": group,
            "fold": 0
        })

    return rows


def collect_detection():

    folder = DATA / "esc50"

    metadata = pd.read_csv(
        folder / "meta" / "esc50.csv"
    )

    rows = []

    for row in metadata.itertuples():

        path = folder / "audio" / row.filename

        label = (
            "cry"
            if row.category == "crying_baby"
            else "other"
        )

        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "label": label,
            "group": str(row.src_file),
            "fold": int(row.fold)
        })

    return rows


def audit_dataset(task):

    if task == "causes":
        rows = collect_causes()
    else:
        rows = collect_detection()

    if not rows:
        raise ValueError("Aucun audio trouvé")

    for row in rows:

        path = ROOT / row["path"]

        try:

            audio, sr = load_audio(path)

            quality = audio_quality(
                audio,
                sr
            )

            row.update(quality)

            row["sample_rate"] = sr

            row["sha256"] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

        except Exception as error:

            row["status"] = "invalid"
            row["error"] = str(error)

    df = pd.DataFrame(rows)

    df.to_csv(
        DATA / f"{task}_audit.csv",
        index=False
    )

    valid = df[
        df["status"] == "ok"
    ].copy()

    if valid.empty:
        raise ValueError(
            "Aucun fichier audio exploitable"
        )

    duplicates = valid["sha256"].duplicated().sum()

    # Retirer les doublons contradictoires
    # ou appartenant à plusieurs groupes.

    bad_hashes = []

    for sha, group in valid.groupby("sha256"):

        if (
            group["label"].nunique() > 1
            or group["group"].nunique() > 1
            or group["fold"].nunique() > 1
        ):

            bad_hashes.append(sha)

    clean = valid[
        ~valid["sha256"].isin(bad_hashes)
    ]

    clean = clean.drop_duplicates(
        subset="sha256"
    )

    # Appliquer les exclusions manuelles.

    exclusion_file = DATA / f"{task}_exclude.txt"

    if exclusion_file.exists():

        excluded = exclusion_file.read_text(
            encoding="utf-8"
        ).splitlines()

        clean = clean[
            ~clean["path"].isin(excluded)
        ]

    clean.to_csv(
        DATA / f"{task}.csv",
        index=False
    )

    print("Dataset :", task)
    print("Avant nettoyage :", len(df))
    print("Doublons :", duplicates)

    print("\nQualité des fichiers :")
    print(df["status"].value_counts())

    print("\nAprès nettoyage :", len(clean))
    print(clean["label"].value_counts())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "task",
        choices=["causes", "detection"]
    )

    args = parser.parse_args()

    audit_dataset(args.task)