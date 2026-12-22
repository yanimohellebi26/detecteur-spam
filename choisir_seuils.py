# choisir_seuils.py — réglages du bot, choisis sur l'entraînement seul (le jeu de test n'est pas lu)
import numpy as np
from sklearn.metrics import fbeta_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from detection import COUVERTURE_MIN, SEUIL_SPAM
from entrainnement import SpamTrainer, creer_pipeline
from pretraitement import couverture

PLIS = 5
REPETITIONS = 5
SEUILS = np.round(np.arange(0.30, 0.91, 0.05), 2)
COUVERTURES = np.round(np.arange(0.30, 0.81, 0.05), 2)
PART_ECARTEE_MAX = 0.02  # part de messages légitimes qu'on accepte de laisser sans réponse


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



def parts_ecartees():
    """Part des messages légitimes et des spams sous chaque couverture, en validation croisée.

    Le vocabulaire vient des autres plis : sur ses propres messages, il serait trop favorable.
    """
    data = SpamTrainer().load_data()
    X_train, _, y_train, _ = SpamTrainer().split()
    messages, y = data["message"].loc[X_train.index].to_numpy(), y_train.to_numpy()
    couvertures = np.zeros((REPETITIONS, len(y)))
    for graine in range(REPETITIONS):
        for train, test in StratifiedKFold(PLIS, shuffle=True, random_state=graine).split(messages, y):
            vocabulaire = creer_pipeline().named_steps["tfidf"].fit(X_train.iloc[train]).vocabulary_
            couvertures[graine, test] = [couverture(message, vocabulaire) or 0 for message in messages[test]]
    return {
        c: (float((couvertures[:, y == 0] < c).mean()), float((couvertures[:, y == 1] < c).mean()))
        for c in COUVERTURES.tolist()
    }


if __name__ == '__main__':
    scores = scores_seuils()
    meilleur = max(scores, key=scores.get)
    print(f"Seuil sur P(spam) : F0,5 moyen ({REPETITIONS} x {PLIS} plis, entraînement seul)")
    for seuil, score in scores.items():
        print(f"{seuil:.2f}  {score:.4f}{'  <- meilleur' if seuil == meilleur else ''}")
    print(f"Seuil du bot (detection.SEUIL_SPAM) : {SEUIL_SPAM}")

    parts = parts_ecartees()
    retenue = max(c for c, (ham, _) in parts.items() if ham <= PART_ECARTEE_MAX)
    print(f"\nCouverture minimale : la plus haute qui écarte au plus {PART_ECARTEE_MAX:.0%} des messages légitimes")
    print("couverture  légitimes écartés  spams écartés")
    for c, (ham, spam) in parts.items():
        print(f"{c:<11.2f} {ham:<18.1%} {spam:.1%}{'  <- retenue' if c == retenue else ''}")
    print(f"Couverture minimale du bot (detection.COUVERTURE_MIN) : {COUVERTURE_MIN}")
