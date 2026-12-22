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


# Liens complets, ou noms de domaine écrits sans http (bit.ly/x, example.com)
LIEN = re.compile(
    r"(?:https?://|www\.)[^ \t\r\n]+"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|co|uk|fr|ly|info|biz|io|mobi)\b(?:/[^ \t\r\n]*)?",
    re.ASCII,
)


def mots_lisibles(text):
    """Mots d'au moins deux lettres (a-z), liens exclus."""
    return [mot for mot in re.sub(r"[^a-z]", " ", LIEN.sub(" ", text.lower())).split() if len(mot) > 1]


def couverture(text, vocabulaire):
    """Part des mots du message connus du modèle ; None s'il n'y a aucun mot à lire.

    Un mot est connu s'il est un mot vide anglais ou si sa racine est dans le vocabulaire TF-IDF.
    """
    mots = mots_lisibles(text)
    if not mots:
        return None
    return sum(mot in STOP_WORDS or STEMMER.stem(mot) in vocabulaire for mot in mots) / len(mots)


def clean_text(text):
    """Minuscules, lettres seules, retrait des mots vides, racinisation (Snowball)."""
    text = re.sub(r"[^a-zA-Z]", " ", text.lower())
    words = [STEMMER.stem(word) for word in text.split() if word not in STOP_WORDS]
    return " ".join(words)
