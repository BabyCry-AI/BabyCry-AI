import librosa
import numpy as np

SAMPLE_RATE = 16000
MAX_DURATION = 7


def load_audio(path):

    audio, sr = librosa.load(
        path,
        sr=None,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio vide")

    if not np.isfinite(audio).all():
        raise ValueError("Signal audio invalide")

    return audio, sr


def audio_quality(audio, sr):

    duration = len(audio) / sr

    rms = float(
        np.sqrt(np.mean(audio ** 2))
    )

    peak = float(
        np.max(np.abs(audio))
    )

    if duration < 0.25:
        status = "too_short"

    elif rms < 0.0001 or peak < 0.001:
        status = "silent"

    else:
        status = "ok"

    return {
        "duration": duration,
        "rms": rms,
        "peak": peak,
        "status": status
    }


def preprocess_audio(audio, sr):

    quality = audio_quality(audio, sr)

    if quality["status"] != "ok":
        raise ValueError(
            quality["status"]
        )

    if sr != SAMPLE_RATE:

        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

    audio = audio[
        :SAMPLE_RATE * MAX_DURATION
    ]

    return audio, SAMPLE_RATE


def extract_features(audio, sr):

    audio, sr = preprocess_audio(
        audio,
        sr
    )

    rms = librosa.feature.rms(
        y=audio
    )

    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
        n_fft=1024
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13,
        n_fft=1024
    )

    features = np.concatenate([
        [np.mean(rms)],
        [np.mean(zcr)],
        [np.mean(centroid)],
        [np.std(centroid)],
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1)
    ])

    return features