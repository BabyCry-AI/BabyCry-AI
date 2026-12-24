# BabyCry AI

Projet semestriel NLP 2026-2027.

## Équipe

- Oumayma Bayar
- Manar Lahouel

## Encadrant

Dr Nizar Omheni

## Objectif

Détecter les pleurs de bébé et étudier
les catégories acoustiques annotées
dans le corpus.

## Technologies

- Python
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Git et GitHub

## Installation

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python check_env.py
```

## Données

```powershell
git clone --depth 1 https://github.com/gveres/donateacry-corpus.git data/donateacry
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/esc50
```

Récupérer les commits utilisés et les
listes d'exclusion de l'équipe.

## Préparation

```powershell
python -m src.data causes
python -m src.data detection
python -m streamlit run review_audio.py
```

Après le contrôle d'écoute, relancer
les deux commandes d'audit.

## TP0

```powershell
python -m starter.leaky_pipeline
python -m starter.explore_my_data causes
python -m starter.bench causes
python -m starter.bench detection
```

## Évaluation finale

```powershell
python -m starter.bench causes --final
python -m starter.bench detection --final
```

## Application

```powershell
python -m streamlit run app.py
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Limites

L'application constitue un prototype
expérimental non médical.
Les catégories ne permettent pas
de confirmer les besoins du bébé.