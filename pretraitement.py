# pretraitement.py
"""Nettoyage du texte, partagé par l'entraînement et la détection.

Le bot doit appliquer aux messages reçus exactement le même nettoyage qu'aux
messages d'entraînement : il est défini ici, une seule fois.
"""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer


def charger_stopwords(langue="english"):
    """Mots vides NLTK ; le corpus est téléchargé au premier usage s'il manque."""
    try:
        return set(stopwords.words(langue))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words(langue))


STEMMER = SnowballStemmer("english")
STOP_WORDS = charger_stopwords()


def clean_text(text):
    """Minuscules, lettres seules, retrait des mots vides, racinisation (Snowball)."""
    text = re.sub(r"[^a-zA-Z]", " ", text.lower())
    words = [STEMMER.stem(word) for word in text.split() if word not in STOP_WORDS]
    return " ".join(words)
