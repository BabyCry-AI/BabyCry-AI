import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.dummy import DummyClassifier

from sklearn.metrics import accuracy_score

from src.audio import load_audio, extract_features
from src.data import ROOT, DATA
from src.split import make_split


df = pd.read_csv(
    DATA / "causes.csv",
    keep_default_na=False
)

train, val, test = make_split(
    df,
    "causes"
)

# Ne pas utiliser le test final

dev = df.iloc[
    np.concatenate([train, val])
].copy()

# Introduire volontairement des copies

dev = pd.concat(
    [dev, dev.head(20)],
    ignore_index=True
)

X = []

for path in dev["path"]:

    audio, sr = load_audio(
        ROOT / path
    )

    features = extract_features(
        audio,
        sr
    )

    X.append(features)

X = np.array(X)

y = dev["label"].to_numpy()

# ERREUR : normalisation globale

X = StandardScaler().fit_transform(X)

tr, te = train_test_split(
    np.arange(len(dev)),
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(
    max_iter=2000
)

model.fit(
    X[tr],
    y[tr]
)

predictions = model.predict(
    X[te]
)

baseline = DummyClassifier(
    strategy="most_frequent"
)

baseline.fit(X[tr], y[tr])

print(
    "Accuracy suspecte :",
    accuracy_score(y[te], predictions)
)

print(
    "Accuracy majoritaire :",
    accuracy_score(
        y[te],
        baseline.predict(X[te])
    )
)

shared = dev.iloc[te]["sha256"].isin(
    dev.iloc[tr]["sha256"]
).sum()

print(
    "Doublons entre train et test :",
    shared
)

print(
    "Groupes partagés :",
    len(
        set(dev.iloc[tr]["group"])
        & set(dev.iloc[te]["group"])
    )
)