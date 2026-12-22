# entrainnement.py
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression  # Meilleur pour le texte
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from pretraitement import STOP_WORDS, clean_text

DOSSIER = Path(__file__).resolve().parent
DONNEES = DOSSIER / "spam.csv"
MODELE = DOSSIER / "spam_model.joblib"


GRAINE = 42


def creer_pipeline():
    """TF-IDF puis régression logistique, dans un seul objet.

    Ajusté sur l'entraînement (ou sur chaque pli), il n'apprend ni vocabulaire ni IDF ailleurs.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),  # Capture les bigrammes
            # Traits présents dans au moins 3 SMS. max_features couperait parmi des ex aequo, départagés
            # différemment d'un processeur à l'autre : le modèle ne serait pas reproductible
            min_df=3,
            stop_words=sorted(STOP_WORDS)
        )),
        ("clf", LogisticRegression(
            class_weight="balanced",  # Gère le déséquilibre
            max_iter=1000
        )),
    ])


class SpamTrainer:
    def __init__(self, data_path=DONNEES):
        self.data_path = data_path
        self.model = creer_pipeline()

    def clean_text(self, text):
        return clean_text(text)

    def load_data(self, dedupliquer=True):
        """SMS étiquetés, un seul exemplaire par texte normalisé.

        Deux SMS qui ne diffèrent que par la casse, les chiffres ou la ponctuation donnent le même
        texte au modèle : en garder un de chaque côté de la séparation fausserait l'évaluation.
        """
        data = pd.read_csv(self.data_path, encoding="ISO-8859-1", usecols=["v1", "v2"])
        data.columns = ["label", "message"]
        data["cleaned"] = data["message"].apply(self.clean_text)
        if dedupliquer:
            data = data.drop_duplicates("cleaned").reset_index(drop=True)
        return data

    def split(self, test_size=0.2):
        """Séparation stratifiée, à graine fixe, faite avant tout ajustement."""
        data = self.load_data()
        y = data["label"].map({"ham": 0, "spam": 1})
        return train_test_split(
            data["cleaned"], y,
            test_size=test_size,
            stratify=y,  # Maintient la distribution des classes
            random_state=GRAINE
        )

    def train(self, test_size=0.2, verbose=True):
        X_train, X_test, y_train, y_test = self.split(test_size)
        self.model.fit(X_train, y_train)

        if verbose:
            print("\nRapport de classification:")
            print(classification_report(y_test, self.model.predict(X_test)))

        return X_test, y_test

    def save_model(self, model_path=MODELE):
        joblib.dump({
            "pipeline": self.model,
            "classes_": ["ham", "spam"]  # Pour l'inverse transform
        }, model_path)


if __name__ == '__main__':
    trainer = SpamTrainer()
    trainer.train()
    trainer.save_model()
    print("\nModèle sauvegardé avec succès!")
