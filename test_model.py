# test_model.py — évaluation du modèle sur le jeu de test (20 %, stratifié, graine 42)
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # génération des figures sans affichage (CI, serveur)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve  # noqa: E402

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

    # Analyse des erreurs : on compare des étiquettes de même nature (ham/spam)
    test_data = trainer.load_data().iloc[y_test.index]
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
