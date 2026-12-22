# test_model.py — évaluation du modèle sur le jeu de test (20 %, stratifié, graine 42)
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # génération des figures sans affichage (CI, serveur)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)

from detection import SEUIL_SPAM, SpamDetector  # noqa: E402
from entrainnement import SpamTrainer  # noqa: E402

DOSSIER = Path(__file__).resolve().parent


def evaluer_modele():
    print("⏳ Chargement des données et entraînement du modèle...")
    trainer = SpamTrainer()
    X_test, y_test = trainer.train(verbose=False)

    # Prédictions
    print("\n🔍 Évaluation des performances...")
    y_pred = trainer.model.predict(X_test)
    y_proba = trainer.model.predict_proba(X_test)[:, 1]

    # Rapport de classification détaillé
    print("\n📊 Rapport de classification:")
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam'], digits=3))

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    print("Matrice de confusion (lignes = réel, colonnes = prédit, ordre ham/spam):")
    print(cm)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'],
                yticklabels=['Ham', 'Spam'])
    plt.xlabel('Prédit')
    plt.ylabel('Réel')
    plt.title('Matrice de Confusion')
    plt.savefig(DOSSIER / 'confusion_matrix.png')
    print("\n✅ Matrice de confusion sauvegardée dans confusion_matrix.png")

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    print(f"AUC ROC : {roc_auc:.4f}")
    print(f"Aire précision-rappel : {average_precision_score(y_test, y_proba):.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label='Courbe ROC (AUC = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('Taux Faux Positifs')
    plt.ylabel('Taux Vrais Positifs')
    plt.title('Courbe ROC')
    plt.legend(loc="lower right")
    plt.savefig(DOSSIER / 'roc_curve.png')
    print("✅ Courbe ROC sauvegardée dans roc_curve.png")

    # Effet du seuil de décision (celui du bot vient de choisir_seuils.py, pas de ce tableau)
    print(f"\n🎚️ Classe spam selon le seuil sur P(spam) (bot : {SEUIL_SPAM}):")
    print("seuil  précision  rappel  F1     faux positifs  faux négatifs")
    for seuil in (0.5, 0.6, 0.7):
        pred = (y_proba >= seuil).astype(int)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="binary")
        _, fp, fn, _ = confusion_matrix(y_test, pred).ravel()
        print(f"{seuil:<6} {p:<10.3f} {r:<7.3f} {f:<6.3f} {fp:<14} {fn}")

    # Verdicts tels que le bot les donne : seuil et couverture du vocabulaire
    messages = trainer.load_data()["message"].loc[y_test.index]
    with tempfile.TemporaryDirectory() as dossier:
        chemin = Path(dossier) / "spam_model.joblib"
        trainer.save_model(chemin)
        detecteur = SpamDetector(chemin)
        verdicts = messages.map(lambda message: detecteur.predict(message)["label"])
    print("\n🤖 Verdicts du bot (lignes = réel):")
    print(pd.crosstab(y_test.map({0: "ham", 1: "spam"}).rename("réel"), verdicts.rename("verdict")))

    # Analyse des erreurs : on compare des étiquettes de même nature (ham/spam)
    test_data = trainer.load_data().loc[y_test.index]
    test_data['prediction'] = pd.Series(y_pred, index=y_test.index).map({0: 'ham', 1: 'spam'})
    errors = test_data[test_data['label'] != test_data['prediction']]

    print(f"\n🔧 Erreurs d'analyse ({len(errors)} cas sur {len(test_data)}):")
    if len(errors):
        print(errors.sample(n=min(5, len(errors)), random_state=0)[['message', 'label', 'prediction']])

    # Sauvegarde des erreurs
    errors.to_csv(DOSSIER / 'erreurs_analyse.csv', index=False)
    print("\n📝 Erreurs sauvegardées dans erreurs_analyse.csv")

    return {"auc": roc_auc, "confusion_matrix": cm, "erreurs": len(errors)}


if __name__ == '__main__':
    evaluer_modele()
    print("\n🎯 Analyse terminée. Vérifiez les fichiers générés!")
