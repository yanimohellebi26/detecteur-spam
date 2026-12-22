# exporter_web.py — écrit web/modele.json, le modèle que la page de démo exécute dans le navigateur
import json
from pathlib import Path

from detection import COUVERTURE_MIN, SEUIL_SPAM
from entrainnement import SpamTrainer
from pretraitement import STOP_WORDS

SORTIE = Path(__file__).resolve().parent / "web" / "modele.json"


def exporter():
    """Vocabulaire, IDF et coefficients du modèle entraîné, avec les règles du bot."""
    trainer = SpamTrainer()
    trainer.train(verbose=False)
    tfidf, clf = trainer.model.named_steps["tfidf"], trainer.model.named_steps["clf"]
    traits = {
        trait: [round(float(tfidf.idf_[i]), 6), round(float(clf.coef_[0][i]), 6)]
        for trait, i in sorted(tfidf.vocabulary_.items())
    }
    return {
        "seuil": SEUIL_SPAM,
        "couverture_min": COUVERTURE_MIN,
        "constante": round(float(clf.intercept_[0]), 6),
        "mots_vides": sorted(STOP_WORDS),
        "traits": traits,
    }


if __name__ == '__main__':
    modele = exporter()
    SORTIE.write_text(json.dumps(modele, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{SORTIE.name} : {len(modele['traits'])} traits, {SORTIE.stat().st_size / 1000:.0f} ko")
