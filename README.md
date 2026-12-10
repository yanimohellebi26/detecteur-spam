# Détecteur de Spam + Chatbot Telegram

Système de **détection de spam par machine learning** couplé à un **chatbot Telegram** pour classifier des messages en temps réel.

## Fonctionnalités

- Détection spam/ham avec modèle ML entraîné (`spam_model.joblib`)
- Chatbot Telegram interactif pour tester le modèle
- Visualisations : matrice de confusion, courbe ROC

## Structure

```
├── pretraitement.py         # Nettoyage du texte (partagé entraînement / détection)
├── entrainnement.py         # Entraînement du modèle (scikit-learn)
├── detection.py             # Module de détection spam
├── chatbot.py               # Bot Telegram (python-telegram-bot)
├── test_model.py            # Évaluation du modèle
├── spam.csv                 # Dataset d'entraînement
├── confusion_matrix.png     # Matrice de confusion
└── roc_curve.png            # Courbe ROC-AUC
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Les stopwords NLTK sont téléchargés au premier lancement.

## Utilisation

```bash
# Entraîner le modèle (sinon il est entraîné au premier lancement du bot)
python entrainnement.py

# Lancer le chatbot Telegram (jeton fourni par @BotFather)
export TELEGRAM_BOT_TOKEN=...
python chatbot.py
```

## Tests

```bash
python test_model.py
```

Le script réentraîne le modèle, l'évalue sur le jeu de test (20 %, stratifié, graine 42), affiche le rapport de classification, la matrice de confusion et l'AUC, régénère `confusion_matrix.png` et `roc_curve.png`, et écrit les messages mal classés dans `erreurs_analyse.csv`.

## Technologies

`Python` · `scikit-learn` · `Telegram Bot API` · NLP · Machine Learning
