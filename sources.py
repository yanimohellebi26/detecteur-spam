# sources.py — corpus externes, téléchargés à la demande et jamais redistribués
"""Smishing récent et messages légitimes d'autres sources que la SMS Spam Collection.

Fichiers placés dans donnees_externes/ (ignoré par git) :
- smishing : Smishing-Dataset-IMC25 (Agarwal et al., IMC 2025), CC BY 4.0, signalements publics ;
- légitimes en français : 88milSMS (Panckhurst et al., 2016), CC BY 4.0, SMS authentiques de 2011 ;
- légitimes en anglais : SAMSum, partie test (Gliwa et al., 2019), CC BY-NC-ND 4.0, messages de
  messagerie rédigés par des linguistes : ils ne servent qu'à l'évaluation, jamais à l'entraînement.
  Le NUS SMS Corpus est écarté : la SMS Spam Collection en vient ;
- messages de service en anglais : ExAIS_SMS (Onashoga et al., 2015), SMS reçus par 20 personnes au Nigeria. Le
  dépôt ne déclare pas de licence : le jeu ne sert qu'à l'évaluation et n'est ni redistribué ni appris.

Les messages de service appris sont, eux, versionnés dans messages_service.csv, avec leur licence et leur adresse.
"""
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

DONNEES = Path(__file__).resolve().parent / "donnees_externes"
HF = "https://huggingface.co"
E5 = f"{HF}/intfloat/multilingual-e5-small/resolve/main/onnx"
SOURCES = {
    "smishing_imc25.csv": "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/HEAD/"
                          "dataset/final_dataset_output.csv",
    "88milsms.zip": "https://hdl.handle.net/11403/comere/cmr-88milsms/cmr-88milsms-tei-v1.zip",
    "samsum_test.csv": f"{HF}/datasets/knkarthick/samsum/resolve/main/test.csv",
    "exais_sms.zip": "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
                     "228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip",
    "e5_model.onnx": f"{E5}/model.onnx",
    "e5_tokenizer.json": f"{E5}/tokenizer.json",
}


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


def charger_smishing_date(langue):
    """Textes et année du signalement, pour les seuls messages dont la date contient une année.

    Le champ time est rempli à 91 %, mais surtout par des heures ou des dates relatives
    (« Today 8:03 PM ») : elles ne disent pas si un message est plus récent qu'un autre.
    """
    data = pd.read_csv(fichier("smishing_imc25.csv"))
    data = data[data["language"] == langue]
    annee = data["time"].astype("string").str.extract(r"\b(20(?:1[7-9]|2[0-4]))\b")[0]
    return pd.DataFrame({"message": data["text"], "annee": annee}).dropna().astype({"annee": int})


def charger_88milsms(avec_auteur=False):
    ns = "{http://www.tei-c.org/ns/1.0}"
    with zipfile.ZipFile(fichier("88milsms.zip")) as archive:
        racine = ET.fromstring(archive.read("cmr-88milsms-tei-v1.xml"))
    posts = list(racine.iter(f"{ns}post"))
    messages = pd.Series([" ".join(" ".join(post.itertext()).split()) for post in posts])
    if avec_auteur:
        return pd.DataFrame({"message": messages, "auteur": [post.get("who") for post in posts]})
    return messages


# Expéditeurs d'ExAIS_SMS dont les messages sont automatiques, choisis avant de regarder la moindre prédiction
EXPEDITEURS_SERVICE = {
    "banque": {"GTBANK", "FIRSTBANK", "ZENITHBANK", "DIAMOND", "ACCESS BANK"},
    "opérateur": {"AIRTEL", "AIRTEL NG", "AIRTELNG", "AIRTEL TALK", "AIRTELERC", "ETISALAT", "EXTRACREDIT", "MTN VTU",
                  "MTN-DATA", "MTN BACKUP"},
}


def charger_exais_service():
    """SMS reçus d'une banque ou d'un opérateur et étiquetés légitimes par les auteurs du corpus."""
    lignes = []
    with zipfile.ZipFile(fichier("exais_sms.zip")) as archive:
        for nom in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            for ligne in archive.read(nom).decode("cp1252", "replace").splitlines():
                champs = ligne.split(",", 7)  # le texte, en dernier, contient des virgules sans guillemets
                if len(champs) < 8 or champs[1] != "receive" or champs[6].strip().upper() != "HAM":
                    continue
                for genre, expediteurs in EXPEDITEURS_SERVICE.items():
                    if champs[2].strip().upper() in expediteurs:
                        lignes.append((champs[7].rstrip(", ").strip(), genre))
    return pd.DataFrame(lignes, columns=["message", "genre"])


def charger_samsum():
    lignes = pd.read_csv(fichier("samsum_test.csv"))["dialogue"].str.split(r"\r?\n").explode()
    return lignes.str.replace(r"^[^:]{1,30}:\s*", "", regex=True)  # retire le nom de l'auteur
