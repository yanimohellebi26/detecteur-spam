# evaluer_externe.py — le modèle de 2011 face à des messages d'autres sources, sans réentraînement
"""Rappel sur du smishing récent, fausses alertes sur des messages légitimes, en anglais et en français.

Deux modèles entraînés sur les mêmes SMS (SMS Spam Collection, partie entraînement) :
- le modèle du projet (TF-IDF + régression logistique), avec les règles du bot ;
- une régression logistique sur des embeddings multilingues (multilingual-e5-small, ONNX, sans torch).

    python evaluer_externe.py --sans-embeddings     # quelques secondes
    pip install onnxruntime "tokenizers>=1"
    python evaluer_externe.py                       # comparaison complète, sur CPU
    python evaluer_externe.py --echantillon 100     # essai rapide

Sources, téléchargées dans donnees_externes/ (ignoré par git, rien n'est redistribué) :
- smishing : Smishing-Dataset-IMC25 (Agarwal et al., IMC 2025), CC BY 4.0, signalements publics ;
- légitimes en français : 88milSMS (Panckhurst et al., 2016), CC BY 4.0, SMS authentiques de 2011 ;
- légitimes en anglais : SAMSum, partie test (Gliwa et al., 2019), CC BY-NC-ND 4.0, messages de
  messagerie rédigés par des linguistes. Le NUS SMS Corpus est écarté : la SMS Spam Collection en vient.
"""
import argparse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from detection import COUVERTURE_MIN, SEUIL_SPAM
from entrainnement import GRAINE, SpamTrainer
from pretraitement import clean_text, couverture

DONNEES = Path(__file__).resolve().parent / "donnees_externes"
HF = "https://huggingface.co"
E5 = f"{HF}/intfloat/multilingual-e5-small/resolve/main/onnx"
SOURCES = {
    "smishing_imc25.csv": "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/HEAD/"
                          "dataset/final_dataset_output.csv",
    "88milsms.zip": "https://hdl.handle.net/11403/comere/cmr-88milsms/cmr-88milsms-tei-v1.zip",
    "samsum_test.csv": f"{HF}/datasets/knkarthick/samsum/resolve/main/test.csv",
    "e5_model.onnx": f"{E5}/model.onnx",
    "e5_tokenizer.json": f"{E5}/tokenizer.json",
}
MAX_LEGITIMES = 5000  # par langue, tirés au hasard (graine fixe)
SEUILS_EMBEDDINGS = np.round(np.arange(0.30, 0.991, 0.01), 2)
PREVALENCE = 0.115  # part de spam de la SMS Spam Collection dédupliquée


def fichier(nom):
    chemin = DONNEES / nom
    if not chemin.exists():
        DONNEES.mkdir(exist_ok=True)
        print(f"Téléchargement de {nom}...")
        requete = urllib.request.Request(SOURCES[nom], headers={"User-Agent": "Mozilla/5.0"})
        partiel = chemin.with_suffix(".partiel")
        with urllib.request.urlopen(requete, timeout=120) as reponse, open(partiel, "wb") as sortie:
            while bloc := reponse.read(1 << 20):
                sortie.write(bloc)
        partiel.rename(chemin)
    return chemin


def charger_smishing(langue):
    data = pd.read_csv(fichier("smishing_imc25.csv"))
    return data.loc[data["language"] == langue, "text"]


def charger_88milsms():
    ns = "{http://www.tei-c.org/ns/1.0}"
    with zipfile.ZipFile(fichier("88milsms.zip")) as archive:
        racine = ET.fromstring(archive.read("cmr-88milsms-tei-v1.xml"))
    return pd.Series([" ".join(" ".join(post.itertext()).split()) for post in racine.iter(f"{ns}post")])


def charger_samsum():
    lignes = pd.read_csv(fichier("samsum_test.csv"))["dialogue"].str.split(r"\r?\n").explode()
    return lignes.str.replace(r"^[^:]{1,30}:\s*", "", regex=True)  # retire le nom de l'auteur


def preparer(messages, deja_vus):
    """Balises d'anonymisation retirées, doublons et messages de la SMS Spam Collection écartés.

    Les liens et numéros du jeu de smishing sont remplacés par <URL>, <PHONE_NUMBER>... : le modèle
    ne peut donc pas s'appuyer sur eux, ce qui peut baisser un peu le rappel mesuré.
    """
    messages = messages.dropna().str.replace(r"<[A-Za-z_]+>|\[_\w+_\]", " ", regex=True).str.strip()
    messages = messages[messages.str.contains(r"[^\W\d_]", regex=True)]
    normalises = messages.map(clean_text)
    uniques = ~normalises.duplicated()
    communs = normalises.isin(deja_vus)
    bilan = {
        "lus": len(messages),
        "doublons": int((~uniques).sum()),
        "communs": int((uniques & communs).sum()),
    }
    return messages[uniques & ~communs].reset_index(drop=True), bilan


class ModeleTfidf:
    nom = "TF-IDF (projet)"

    def __init__(self, messages, y):
        trainer = SpamTrainer()
        self.pipeline = trainer.model.fit(messages.map(clean_text), y)
        self.vocabulaire = self.pipeline.named_steps["tfidf"].vocabulary_
        self.seuil = SEUIL_SPAM

    def proba(self, messages):
        return self.pipeline.predict_proba(messages.map(clean_text))[:, 1]

    def indetermines(self, messages, proba):
        connus = messages.map(lambda m: couverture(m, self.vocabulaire)).to_numpy(dtype=float)
        return np.isnan(connus) | ((proba < self.seuil) & (connus < COUVERTURE_MIN))


class ModeleEmbeddings:
    nom = "Embeddings e5-small"
    REMPLISSAGE = 1  # identifiant de <pad> dans XLM-R

    def __init__(self, messages, y):
        import onnxruntime
        from tokenizers import Tokenizer, Truncation

        tokenizer = Tokenizer.from_file(str(fichier("e5_tokenizer.json")))
        tokenizer.truncation = Truncation(max_length=256)
        self.tokenizer = tokenizer.compile()
        self.session = onnxruntime.InferenceSession(
            str(fichier("e5_model.onnx")), providers=["CPUExecutionProvider"])
        X = self.encoder(messages)
        # Seuil choisi comme celui du bot : F0,5 en validation croisée sur l'entraînement
        scores = np.zeros(len(SEUILS_EMBEDDINGS))
        for graine in range(5):
            plis = StratifiedKFold(5, shuffle=True, random_state=graine)
            proba = cross_val_predict(self.classifieur(), X, y, cv=plis, method="predict_proba")[:, 1]
            scores += [fbeta_score(y, proba >= seuil, beta=0.5) for seuil in SEUILS_EMBEDDINGS]
        self.seuil = float(SEUILS_EMBEDDINGS[scores.argmax()])
        self.clf = self.classifieur().fit(X, y)

    @staticmethod
    def classifieur():
        return LogisticRegression(class_weight="balanced", max_iter=2000)

    def encoder(self, messages, lot=64):
        textes = ["query: " + m for m in messages]
        ordre = np.argsort([len(t) for t in textes])  # lots de longueurs voisines : moins de remplissage
        vecteurs = np.zeros((len(textes), 384), dtype=np.float32)
        entrees = {e.name for e in self.session.get_inputs()}
        for debut in range(0, len(ordre), lot):
            indices = ordre[debut:debut + lot]
            codes = [list(c.ids) for c in self.tokenizer.encode_batch([textes[i] for i in indices])]
            ids = np.full((len(codes), max(map(len, codes))), self.REMPLISSAGE, dtype=np.int64)
            masque = np.zeros_like(ids)
            for ligne, code in enumerate(codes):
                ids[ligne, :len(code)] = code
                masque[ligne, :len(code)] = 1
            champs = {"input_ids": ids, "attention_mask": masque, "token_type_ids": np.zeros_like(ids)}
            jetons = self.session.run(None, {k: v for k, v in champs.items() if k in entrees})[0]
            moyenne = (jetons * masque[..., None]).sum(axis=1) / masque.sum(axis=1, keepdims=True)
            # Norme 10 et non 1 : des composantes trop petites seraient écrasées par la régularisation
            vecteurs[indices] = 10 * moyenne / np.linalg.norm(moyenne, axis=1, keepdims=True)
        return vecteurs

    def proba(self, messages):
        return self.clf.predict_proba(self.encoder(messages))[:, 1]

    def indetermines(self, messages, proba):
        return np.zeros(len(messages), dtype=bool)


def fr(valeur):
    return f"{valeur:.3f}".replace(".", ",")


def evaluer(modele, spams, legitimes):
    p_spam, p_ham = modele.proba(spams), modele.proba(legitimes)
    i_spam, i_ham = modele.indetermines(spams, p_spam), modele.indetermines(legitimes, p_ham)
    rappel = ((p_spam >= modele.seuil) & ~i_spam).mean()
    fausses_alertes = ((p_ham >= modele.seuil) & ~i_ham).mean()
    # Les effectifs des deux sources sont arbitraires : précision et F1 sont ramenés à une même prévalence
    vrais, faux = PREVALENCE * rappel, (1 - PREVALENCE) * fausses_alertes
    precision = vrais / (vrais + faux) if vrais + faux else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    auc = roc_auc_score(np.r_[np.ones(len(p_spam)), np.zeros(len(p_ham))], np.r_[p_spam, p_ham])
    return [fr(v) for v in (rappel, fausses_alertes, precision, f1, auc, i_spam.mean(), i_ham.mean())]


def main():
    parser = argparse.ArgumentParser(description="Évaluation hors du corpus d'entraînement")
    parser.add_argument("--sans-embeddings", action="store_true", help="n'évalue que le modèle du projet")
    parser.add_argument("--echantillon", type=int, help="limite chaque jeu à N messages (essai)")
    args = parser.parse_args()

    corpus = SpamTrainer().load_data()
    X_train, _, y_train, _ = SpamTrainer().split()
    messages_train = corpus["message"].loc[X_train.index]
    if args.echantillon:
        messages_train = messages_train.sample(min(10 * args.echantillon, len(messages_train)), random_state=GRAINE)
        y_train = y_train.loc[messages_train.index]
    deja_vus = set(corpus["cleaned"])

    jeux = {}
    print("| Jeu | Lus | Doublons retirés | Communs avec la SMS Spam Collection | Évalués |")
    print("|---|---|---|---|---|")
    for langue, code, legitimes in (("anglais", "English", charger_samsum), ("français", "French", charger_88milsms)):
        paire = []
        for nom, source, maximum in ((f"smishing, {langue}", charger_smishing(code), None),
                                     (f"légitimes, {langue}", legitimes(), MAX_LEGITIMES)):
            messages, bilan = preparer(source, deja_vus)
            limite = min(len(messages), args.echantillon or maximum or len(messages))
            messages = messages.sample(limite, random_state=GRAINE).reset_index(drop=True)
            print(f"| {nom} | {bilan['lus']} | {bilan['doublons']} | {bilan['communs']} | {len(messages)} |")
            paire.append(messages)
        jeux[langue] = paire

    classes = [ModeleTfidf] if args.sans_embeddings else [ModeleTfidf, ModeleEmbeddings]
    modeles = [classe(messages_train, y_train) for classe in classes]
    print(f"\nPrécision et F1 ramenés à {PREVALENCE:.1%} de spams (part du corpus d'entraînement)\n".replace(".", ","))
    print("| Langue | Modèle (seuil) | Rappel | Fausses alertes | Précision | F1 | AUC "
          "| Spams indéterminés | Légitimes indéterminés |")
    print("|---|---|---|---|---|---|---|---|---|")
    for langue, (spams, legitimes) in jeux.items():
        for modele in modeles:
            seuil = f"{modele.seuil:.2f}".replace(".", ",")
            print(f"| {langue} | {modele.nom} ({seuil}) | " + " | ".join(evaluer(modele, spams, legitimes)) + " |")


if __name__ == '__main__':
    main()
