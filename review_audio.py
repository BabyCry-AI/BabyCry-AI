from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.title("BabyCry AI - Vérification des données")

task = st.selectbox(
    "Dataset",
    ["causes", "detection"]
)

audit_file = ROOT / "data" / f"{task}_audit.csv"

if not audit_file.exists():

    st.error("Exécuter d'abord l'audit")

    st.stop()

df = pd.read_csv(audit_file)

df = df[df["status"] == "ok"]

label = st.selectbox(
    "Catégorie",
    sorted(df["label"].unique())
)

files = df[df["label"] == label]

selected = st.selectbox(
    "Fichier audio",
    files["path"].tolist()
)

row = files[
    files["path"] == selected
].iloc[0]

st.audio(
    (ROOT / selected).read_bytes(),
    format="audio/wav"
)

st.write("Durée :", row["duration"])
st.write("RMS :", row["rms"])

status = st.radio(
    "Observation",
    ["keep", "exclude"],
    format_func=lambda x: (
        "Conserver"
        if x == "keep"
        else "Exclure"
    )
)

note = st.text_input("Commentaire")

review_file = ROOT / "data" / f"{task}_review.csv"

if st.button("Enregistrer"):

    if review_file.exists():

        review = pd.read_csv(review_file)

        review = review[
            review["path"] != selected
        ]

    else:

        review = pd.DataFrame(
            columns=[
                "path",
                "status",
                "note"
            ]
        )

    new_row = pd.DataFrame([{
        "path": selected,
        "status": status,
        "note": note
    }])

    review = pd.concat(
        [review, new_row],
        ignore_index=True
    )

    review.to_csv(
        review_file,
        index=False
    )

    excluded = review.loc[
        review["status"] == "exclude",
        "path"
    ]

    (ROOT / "data" / f"{task}_exclude.txt").write_text(
        "\n".join(excluded),
        encoding="utf-8"
    )

    st.success("Vérification enregistrée")