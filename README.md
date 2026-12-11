# Détecteur de spam + chatbot Telegram

[![CI](https://github.com/yanimohellebi26/detecteur-spam/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/detecteur-spam/actions/workflows/ci.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanimohellebi26/detecteur-spam/blob/main/demo.ipynb)

**Démo :** <https://colab.research.google.com/github/yanimohellebi26/detecteur-spam/blob/main/demo.ipynb>

Classification **spam / ham** de messages courts par machine learning (TF-IDF + régression logistique), exposée par un **bot Telegram** qui répond en temps réel.

Le pipeline complet tient en quatre fichiers : nettoyage du texte, entraînement, détection avec seuil réglable, bot.

**Démo sans rien installer :** le notebook [`demo.ipynb`](demo.ipynb) s'affiche sur GitHub avec les sorties d'une exécution réelle (données, métriques, courbes, choix du seuil, erreurs du modèle, essais sur des messages). Ouvert dans Colab (lien ci-dessus), il s'exécute sans clé ni jeton et permet de tester ses propres messages.

## Résultats

Jeu de données : [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida et Gómez Hidalgo, 2011), 5 572 SMS en anglais dont 747 spams (13 %).
Évaluation sur 20 % des messages (1 115), tirés de façon stratifiée avec la graine 42 ; le modèle n'a pas vu ces messages à l'entraînement.

| Classe | Précision | Rappel | F1 | Effectif |
|---|---|---|---|---|
| ham | 0,989 | 0,993 | 0,991 | 966 |
| spam | 0,952 | 0,926 | 0,939 | 149 |

Exactitude 0,984 · **AUC ROC 0,985** · 18 messages mal classés sur 1 115 (7 faux positifs, 11 faux négatifs).

| Matrice de confusion (seuil 0,5) | Courbe ROC |
|---|---|
| ![Matrice de confusion](confusion_matrix.png) | ![Courbe ROC](roc_curve.png) |

Le bot ne déclare un message spam que si P(spam) ≥ 0,6 : on accepte de laisser passer un peu plus de spams pour moins souvent signaler à tort un message légitime.

| Seuil | Précision spam | Rappel spam | F1 | Faux positifs | Faux négatifs |
|---|---|---|---|---|---|
| 0,5 | 0,952 | 0,926 | 0,939 | 7 | 11 |
| **0,6 (bot)** | **0,979** | **0,919** | **0,948** | **3** | **12** |
| 0,7 | 0,985 | 0,866 | 0,921 | 2 | 20 |

Tous ces chiffres sont produits par `python test_model.py` (voir [Tests](#tests)), ici avec scikit-learn 1.9.1 (job Python 3.11 de la CI). Avec scikit-learn 1.10.0 (job Python 3.13), un message légitime de plus est classé spam : 8 faux positifs au seuil 0,5 et 4 au seuil 0,6, exactitude 0,983 ; l'AUC ROC (0,985) et les faux négatifs ne changent pas.

## Le bot

Le bot répond à chaque message texte par un verdict et la confiance du modèle dans ce verdict. Réponses réelles du gestionnaire de messages (`chatbot.formater_reponse`) :

```text
> WINNER!! Claim your free prize now!!!

🚨 ALERTE SPAM DÉTECTÉE!

Confiance: 94%
Type: SPAM

Conseil: Ne cliquez sur aucun lien et ne répondez pas
```

```text
> Hey, are we still meeting for lunch tomorrow at noon?

✅ MESSAGE SÛR

Confiance: 97%
Type: Ham
```

## Fonctionnement

```text
message ──► pretraitement.clean_text ──► TF-IDF ──► régression logistique ──► P(spam) ≥ seuil ?
            minuscules, lettres seules,   unigrammes      class_weight="balanced"
            mots vides NLTK, racinisation  et bigrammes,  (spams minoritaires)
            Snowball                       3 000 traits
```

- `pretraitement.py` : un seul nettoyage, partagé par l'entraînement et le bot, pour que le modèle voie en production exactement ce qu'il a vu à l'entraînement.
- `entrainnement.py` : vectorisation TF-IDF et régression logistique (scikit-learn), sauvegarde dans `spam_model.joblib`.
- `detection.py` : `SpamDetector.predict(texte, confidence_threshold)` ; si `spam_model.joblib` n'existe pas, le modèle est entraîné puis sauvegardé (environ 1,5 s). Le modèle sérialisé n'est donc pas versionné.
- `chatbot.py` : bot [python-telegram-bot](https://python-telegram-bot.org/) v21+, en polling.

### Limites

- Le modèle est entraîné sur des SMS **anglais** : un message en français est mal analysé (le nettoyage ne garde que les lettres a-z et les mots vides sont anglais). Par exemple, « Gagnez 1 million € maintenant! » est classé ham.
- Le corpus a été publié en 2011 : les arnaques actuelles (faux colis, faux conseillers bancaires, liens raccourcis) y sont peu représentées.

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

# Lancer le bot Telegram (jeton fourni par @BotFather)
export TELEGRAM_BOT_TOKEN=...
python chatbot.py
```

Le jeton peut aussi être placé dans un fichier `.env` (ignoré par git) sur le modèle de `.env.example`.

```python
from detection import SpamDetector

SpamDetector().predict("URGENT! You have won a FREE prize, call now", confidence_threshold=0.6)
# {'is_spam': True, 'label': 'spam', 'confidence': ..., 'spam_probability': ..., ...}
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .          # lint
pytest -q             # tests unitaires et garde-fous de performance
python test_model.py  # évaluation complète
```

La CI GitHub Actions (`.github/workflows/ci.yml`) lance ces trois commandes sous Python 3.11 et 3.13.

`test_model.py` réentraîne le modèle, l'évalue sur le jeu de test, affiche le rapport de classification, la matrice de confusion, l'AUC et l'effet du seuil, régénère `confusion_matrix.png` et `roc_curve.png`, et écrit les messages mal classés dans `erreurs_analyse.csv`.

## Structure

```text
├── pretraitement.py      # Nettoyage du texte (partagé entraînement / détection)
├── entrainnement.py      # Entraînement du modèle (scikit-learn)
├── detection.py          # SpamDetector : chargement du modèle et prédiction
├── chatbot.py            # Bot Telegram (python-telegram-bot)
├── test_model.py         # Évaluation : métriques, figures, erreurs
├── demo.ipynb            # Démo exécutable (Colab)
├── tests/                # Tests pytest
├── spam.csv              # SMS Spam Collection
├── confusion_matrix.png  # Matrice de confusion
└── roc_curve.png         # Courbe ROC
```

## Technologies

`Python` · `scikit-learn` · `NLTK` · `pandas` · `Matplotlib` · `python-telegram-bot` · `pytest` · `GitHub Actions`

## Licence

Code sous licence [MIT](LICENSE). Le jeu de données `spam.csv` (SMS Spam Collection) reste sous la licence de ses auteurs : voir sa [page sur l'UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
