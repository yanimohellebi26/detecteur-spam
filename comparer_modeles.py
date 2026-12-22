# comparer_modeles.py — la régression logistique face à des références simples, sur les mêmes plis
import re

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from entrainnement import GRAINE, SpamTrainer, creer_pipeline

PLIS = 5
REPETITIONS = 5
INDICES = [r"\d", r"\bfree\b", r"\bwin\b", r"\bcall\b", r"\btxt\b"]

MAJORITAIRE = "Classe majoritaire (ham)"
MOTS_CLES = "Règle à mots-clés (2 indices sur 5)"
PROJET = "Régression logistique (projet)"


def compter_indices(message):
    """Nombre d'indices présents parmi : un chiffre, free, win, call, txt."""
    return sum(bool(re.search(motif, message.lower())) for motif in INDICES)


def avec_classifieur(clf):
    """Même TF-IDF que le modèle du projet, avec un autre classifieur."""
    return creer_pipeline().set_params(clf=clf)


MODELES = {
    "Naive Bayes multinomial": lambda: avec_classifieur(MultinomialNB()),
    "SVM linéaire": lambda: avec_classifieur(LinearSVC(class_weight="balanced")),
    PROJET: creer_pipeline,
}


def comparer():
    """Pour chaque modèle, un tableau (plis, 2) : F1 spam et aire précision-rappel."""
    data = SpamTrainer().load_data()
    y = (data["label"] == "spam").astype(int).to_numpy()
    textes = data["cleaned"].to_numpy()
    indices = data["message"].map(compter_indices).to_numpy()
    resultats = {nom: [] for nom in [MAJORITAIRE, MOTS_CLES, *MODELES]}

    plis = RepeatedStratifiedKFold(n_splits=PLIS, n_repeats=REPETITIONS, random_state=GRAINE)
    for train, test in plis.split(textes, y):
        sorties = {
            MAJORITAIRE: (np.zeros(len(test)), np.zeros(len(test))),
            MOTS_CLES: (indices[test] >= 2, indices[test]),
        }
        for nom, creer in MODELES.items():
            # Le TF-IDF est réajusté dans chaque pli, sur sa seule partie entraînement
            modele = creer().fit(textes[train], y[train])
            if hasattr(modele, "decision_function"):
                score = modele.decision_function(textes[test])
            else:
                score = modele.predict_proba(textes[test])[:, 1]
            sorties[nom] = (modele.predict(textes[test]), score)
        for nom, (prediction, score) in sorties.items():
            resultats[nom].append((
                f1_score(y[test], prediction, zero_division=0),
                average_precision_score(y[test], score),
            ))
    return {nom: np.array(valeurs) for nom, valeurs in resultats.items()}


def fr(valeur, signe=""):
    return format(valeur, signe + ".3f").replace(".", ",")


if __name__ == '__main__':
    resultats = comparer()
    print(f"Moyenne ± écart-type sur {REPETITIONS} x {PLIS} plis stratifiés, SMS dédupliqués\n")
    print("| Modèle | F1 spam | Aire précision-rappel |")
    print("|---|---|---|")
    for nom, valeurs in resultats.items():
        f1, ap = valeurs.mean(axis=0)
        f1_e, ap_e = valeurs.std(axis=0, ddof=1)
        print(f"| {nom} | {fr(f1)} ± {fr(f1_e)} | {fr(ap)} ± {fr(ap_e)} |")

    print("\nÉcart de la régression logistique, pli par pli :")
    for nom, valeurs in resultats.items():
        if nom == PROJET:
            continue
        ecart = resultats[PROJET] - valeurs
        f1, ap = ecart.mean(axis=0)
        f1_gagnes, ap_gagnes = (ecart > 0).sum(axis=0)
        print(f"- {nom} : F1 {fr(f1, '+')} (meilleure sur {f1_gagnes} plis sur {len(ecart)}), "
              f"aire {fr(ap, '+')} ({ap_gagnes} plis sur {len(ecart)})")
