# detection.py
from pathlib import Path

import joblib

from pretraitement import clean_text

MODELE = Path(__file__).resolve().parent / "spam_model.joblib"


class SpamDetector:
    def __init__(self, model_path=MODELE):
        self.load_model(Path(model_path))

    def clean_text(self, text):
        """Même nettoyage qu'à l'entraînement (module pretraitement)."""
        return clean_text(text)

    def load_model(self, model_path):
        """Charge le modèle ; l'entraîne et le sauvegarde d'abord s'il n'existe pas."""
        if not model_path.exists():
            from entrainnement import SpamTrainer

            trainer = SpamTrainer()
            trainer.train(verbose=False)
            trainer.save_model(model_path)
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.classes = model_data['classes_']  # ['ham', 'spam']
        except Exception as e:
            raise ValueError(f"Erreur de chargement du modèle: {str(e)}")

    def predict(self, text, confidence_threshold=0.7):
        """Prédiction avec seuil de décision ajustable sur la probabilité de spam"""
        try:
            # Nettoyage du texte identique à l'entraînement
            cleaned_text = self.clean_text(text)

            # Vectorisation
            vector = self.vectorizer.transform([cleaned_text])

            # Prédiction probabiliste
            probas = self.model.predict_proba(vector)[0]
            spam_prob = float(probas[1])  # Probabilité pour la classe 'spam'

            # Décision avec seuil
            is_spam = spam_prob >= confidence_threshold
            label = self.classes[1 if is_spam else 0]

            return {
                'is_spam': is_spam,
                'label': label,
                # Confiance dans l'étiquette retenue (et non toujours P(spam))
                'confidence': spam_prob if is_spam else 1 - spam_prob,
                'spam_probability': spam_prob,
                'original_text': text
            }

        except Exception as e:
            return {
                'error': str(e),
                'input_text': text
            }


# Exemple d'utilisation
if __name__ == '__main__':
    detector = SpamDetector()
    test_text = "WINNER!! Claim your free prize now!!!"
    print(detector.predict(test_text))
