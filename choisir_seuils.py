# choisir_seuils.py — réglages du bot, choisis sur l'entraînement seul (le jeu de test n'est pas lu)
import numpy as np
from sklearn.metrics import fbeta_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from detection import SEUIL_SPAM
from entrainnement import SpamTrainer, creer_pipeline

PLIS = 5
REPETITIONS = 5
SEUILS = np.round(np.arange(0.30, 0.91, 0.05), 2)


def scores_seuils():
    """F0,5 moyen de la classe spam pour chaque seuil, en validation croisée répétée.

    F0,5 donne plus de poids à la précision qu'au rappel : signaler à tort un message
    légitime coûte plus cher que laisser passer un spam.
    """
    X_train, _, y_train, _ = SpamTrainer().split()
    scores = []
    for graine in range(REPETITIONS):
        plis = StratifiedKFold(PLIS, shuffle=True, random_state=graine)
        proba = cross_val_predict(creer_pipeline(), X_train, y_train, cv=plis, method="predict_proba")[:, 1]
        scores.append([fbeta_score(y_train, proba >= seuil, beta=0.5) for seuil in SEUILS])
    return dict(zip(SEUILS.tolist(), np.mean(scores, axis=0).tolist(), strict=True))


if __name__ == '__main__':
    scores = scores_seuils()
    meilleur = max(scores, key=scores.get)
    print(f"Seuil sur P(spam) : F0,5 moyen ({REPETITIONS} x {PLIS} plis, entraînement seul)")
    for seuil, score in scores.items():
        print(f"{seuil:.2f}  {score:.4f}{'  <- meilleur' if seuil == meilleur else ''}")
    print(f"Seuil du bot (detection.SEUIL_SPAM) : {SEUIL_SPAM}")
