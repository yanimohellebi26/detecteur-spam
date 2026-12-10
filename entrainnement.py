# entrainnement.py
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression  # Meilleur pour le texte
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from pretraitement import STOP_WORDS, clean_text

DOSSIER = Path(__file__).resolve().parent
DONNEES = DOSSIER / "spam.csv"
MODELE = DOSSIER / "spam_model.joblib"


class SpamTrainer:
    def __init__(self, data_path=DONNEES):
        self.data_path = data_path
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),  # Capture les bigrammes
            max_features=3000,    # Réduit la dimensionnalité
            stop_words=list(STOP_WORDS)
        )
        self.model = LogisticRegression(
            class_weight="balanced",  # Gère le déséquilibre
            max_iter=1000
        )

    def clean_text(self, text):
        return clean_text(text)

    def load_data(self):
        data = pd.read_csv(self.data_path, encoding="ISO-8859-1", usecols=["v1", "v2"])
        data.columns = ["label", "message"]
        data["cleaned"] = data["message"].apply(self.clean_text)
        return data

    def train(self, test_size=0.2, verbose=True):
        data = self.load_data()

        # Vectorisation
        X = self.vectorizer.fit_transform(data["cleaned"])
        y = data["label"].map({"ham": 0, "spam": 1})  # Encodage direct

        # Split équilibré
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,  # Maintient la distribution des classes
            random_state=42
        )

        # Entraînement
        self.model.fit(X_train, y_train)

        # Évaluation
        if verbose:
            print("\nRapport de classification:")
            print(classification_report(y_test, self.model.predict(X_test)))

        return X_test, y_test

    def save_model(self, model_path=MODELE):
        joblib.dump({
            "model": self.model,
            "vectorizer": self.vectorizer,
            "classes_": ["ham", "spam"]  # Pour l'inverse transform
        }, model_path)


if __name__ == '__main__':
    trainer = SpamTrainer()
    trainer.train()
    trainer.save_model()
    print("\nModèle sauvegardé avec succès!")
