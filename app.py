import io
import json
from pathlib import Path

import joblib
import librosa
import librosa.display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.audio import (
    load_audio,
    audio_quality,
    extract_features
)


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="BabyCry AI",
    page_icon="👶",
    layout="centered"
)

st.title("👶 BabyCry AI")

st.subheader(
    "Analyse intelligente des pleurs"
)

st.warning(
    "Prototype de recherche non médical. "
    "Les prédictions ne constituent "
    "pas un diagnostic."
)

uploaded_file = st.file_uploader(
    "Importer un enregistrement audio",
    type=["wav"]
)

if uploaded_file is not None:

    try:

        content = uploaded_file.getvalue()

        # Lecteur audio

        st.subheader("Enregistrement")

        st.audio(
            content,
            format="audio/wav"
        )

        # Charger le vrai signal

        audio, sr = load_audio(
            io.BytesIO(content)
        )

        quality = audio_quality(
            audio,
            sr
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Durée",
            f"{quality['duration']:.2f} s"
        )

        col2.metric(
            "Fréquence",
            f"{sr} Hz"
        )

        # Vérification de la qualité

        if quality["status"] != "ok":

            st.error(
                "Audio trop court ou silencieux. "
                "Aucune prédiction possible."
            )

            st.stop()

        # Forme d'onde

        st.subheader("Forme d'onde")

        segment = audio[:sr * 7]

        fig, ax = plt.subplots(
            figsize=(9, 2.5)
        )

        librosa.display.waveshow(
            segment,
            sr=sr,
            ax=ax,
            color="teal"
        )

        ax.set_xlabel("Temps (secondes)")
        ax.set_ylabel("Amplitude")

        st.pyplot(fig)
        plt.close(fig)

        # Spectrogramme

        st.subheader("Spectrogramme")

        mel = librosa.feature.melspectrogram(
            y=segment,
            sr=sr,
            n_fft=1024
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        fig2, ax2 = plt.subplots(
            figsize=(9, 3)
        )

        image = librosa.display.specshow(
            mel_db,
            sr=sr,
            x_axis="time",
            y_axis="mel",
            ax=ax2
        )

        fig2.colorbar(
            image,
            ax=ax2,
            format="%+2.0f dB"
        )

        st.pyplot(fig2)
        plt.close(fig2)

        # Extraction des caractéristiques

        features = extract_features(
            audio,
            sr
        ).reshape(1, -1)

        # Modèle de détection

        detection_path = (
            ROOT / "outputs"
            / "detection"
            / "model.joblib"
        )

        if not detection_path.exists():

            st.error(
                "Modèle de détection absent."
            )

            st.info(
                "Exécuter starter.bench "
                "detection --final"
            )

            st.stop()

        detection_model = joblib.load(
            detection_path
        )

        detection = detection_model.predict(
            features
        )[0]

        st.subheader("Résultat de détection")

        if detection != "cry":

            st.info(
                "Pleurs non détectés par le modèle"
            )

            st.stop()

        st.success(
            "Pleurs détectés par le modèle"
        )

        # Modèle de classification

        causes_path = (
            ROOT / "outputs"
            / "causes"
            / "model.joblib"
        )

        if not causes_path.exists():

            st.info(
                "Modèle de catégories indisponible"
            )

            st.stop()

        causes_model = joblib.load(
            causes_path
        )

        prediction = causes_model.predict(
            features
        )[0]

        labels = {
            "hungry": "Faim",
            "tired": "Fatigue",
            "discomfort": "Inconfort",
            "belly_pain": "Douleur abdominale",
            "burping": "Besoin de faire un rot"
        }

        st.subheader(
            "Classification expérimentale"
        )

        st.write(
            "Étiquette prédite :",
            labels.get(
                prediction,
                prediction
            )
        )

        # Affichage des scores uniquement si
        # le modèle fournit predict_proba

        if hasattr(
            causes_model,
            "predict_proba"
        ):

            probabilities = (
                causes_model.predict_proba(
                    features
                )[0]
            )

            result = pd.DataFrame({

                "Catégorie": [
                    labels.get(c, c)
                    for c in causes_model.classes_
                ],

                "Score": probabilities
            })

            st.bar_chart(
                result.set_index("Catégorie")
            )

            st.caption(
                "Scores non calibrés : "
                "ils ne constituent pas "
                "des probabilités cliniques."
            )

        else:

            st.caption(
                "Le modèle sélectionné "
                "ne fournit pas de probabilités."
            )

        st.info(
            "Le résultat reste une hypothèse "
            "basée sur les annotations "
            "du corpus d'entraînement."
        )

    except Exception as error:

        st.error(
            f"Erreur audio : {error}"
        )