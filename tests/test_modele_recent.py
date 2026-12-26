"""Le modèle récent : préparation du texte, règle de séparation, parité avec la page web."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modele_recent import (
    DERNIERE_ANNEE_ENTRAINEMENT,
    MESSAGES_SERVICE,
    QUASI_DOUBLON,
    SMS_2011,
    SORTIE,
    charger_exporte,
    charger_jeux,
    charger_service,
    cle,
    couverture,
    ecarter_quasi_doublons,
    lire_messages_service,
    preparer,
    verdicts_recents,
)
from sources import DONNEES

CAS = [
    "",
    "😀🎉",
    "http://bit.ly/x",
    "Votre compte bancaire est bloqué, cliquez sur ce lien pour confirmer votre identité",
    "ANTAI : vous avez un retard de paiement. Réglez avant demain https://antai-regler.fr/x?a=1 ou au 06 12 34 56 78",
    "Assurance Maladie : votre carte vitale expire aujourd'hui, mettez-la à jour",
    "Assurance Maladie : votre carte vitale expire aujourd’hui, mettez-la à jour",
    "Coucou, on se retrouve à midi devant la fac ? J'ai pris des sandwichs",
    "e\u0301te\u0301 à l'œuvre, ÇA MARCHE ÉNORMÉMENT, İstanbul, 𝐅𝐫𝐞𝐞 prize",
    "Your parcel <URL> is on hold <DATE_TIME>, pay the fee [link] or mail me@example.co.uk",
    "Hi mum, I lost my phone. This is my new number, can you send me money?",
    "Colis n°FR0029938:livraison2023 en attente\nfrais 1,99€",
]


def test_memes_effacements_pour_toutes_les_sources():
    attendu = "votre colis arrive frais regler sur"
    for message in ("Votre colis arrive <DATE_TIME>, frais <US_BANK_NUMBER> à régler sur <URL>",
                    "VOTRE colis arrive demain, frais 1,99€ à regler sur https://la-poste.example/x?id=3",
                    "Votre colis arrive aujourd'hui, frais [_code_] à régler sur bit.ly/3xYz"):
        assert cle(message) == attendu


@pytest.mark.parametrize("message", CAS)
def test_la_preparation_garde_les_positions(message):
    if message == CAS[8]:
        pytest.skip("accents décomposés : la page affiche le texte recomposé")
    assert len(preparer(message)) == len(message)


def test_quasi_doublons_ecartes():
    reference = ["dear customer your account has been suspended please verify your details"]
    candidats = [
        "dear customer your account has been suspended please verify your identity",  # proche de la référence
        "votre colis est en attente merci de regler les frais de livraison",
        "votre colis est en attente merci de regler les frais de la livraison",  # proche du précédent
        "netflix votre dernier paiement a ete refuse",
    ]
    assert ecarter_quasi_doublons(candidats, reference) == [1, 3]


def suites(texte):
    texte = f"  {texte}  "
    return {texte[i:i + 4] for i in range(len(texte) - 3)}


CORPUS = ("smishing_imc25.csv", "88milsms.zip", "samsum_test.csv")


@pytest.mark.skipif(not all((DONNEES / nom).exists() for nom in CORPUS),
                    reason="corpus externes non téléchargés (python modele_recent.py)")
def test_separation_dans_le_temps_et_sans_quasi_doublon():
    train, test, sms_test, _ = charger_jeux()
    arnaques_train = train[train["source"] == "IMC25"]
    arnaques_test = test[test["source"] == "IMC25"]
    assert arnaques_train["annee"].max() <= DERNIERE_ANNEE_ENTRAINEMENT < arnaques_test["annee"].min()
    assert set(train["cle"]).isdisjoint(test["cle"]) and set(train["cle"]).isdisjoint(sms_test["cle"])
    assert "SAMSum" not in set(train["source"])

    # Recalcul indépendant de l'indice de Jaccard, sur un échantillon des arnaques de test
    connues = [suites(t) for t in arnaques_train["cle"]]
    for texte in arnaques_test["cle"].sample(150, random_state=0):
        a = suites(texte)
        assert max(len(a & b) / len(a | b) for b in connues) < QUASI_DOUBLON, texte


@pytest.mark.skipif(not (DONNEES / "exais_sms.zip").exists(),
                    reason="ExAIS_SMS non téléchargé (python modele_recent.py)")
def test_fausses_alertes_publiees_sur_les_messages_de_service():
    service = charger_service()
    _, verdict = verdicts_recents(*charger_exporte(), service)
    signales = pd.Series(verdict == "spam").groupby(service["source"]).agg(["sum", "size"])
    assert signales.loc["banque"].tolist() == [68, 137]
    assert signales.loc["opérateur"].tolist() == [115, 143]
    assert signales.loc["modèles de SMS, français"].tolist() == [22, 48]
    assert signales.loc["modèles de SMS, anglais"].tolist() == [12, 24]


def test_messages_de_service_sources_et_separation():
    data = pd.read_csv(MESSAGES_SERVICE)
    assert set(data["licence"]) <= {"MIT", "Apache-2.0", "BSD-3-Clause", "Unlicense"}
    assert data["url"].str.startswith("https://github.com/").all()
    assert not data["message"].str.contains(r"[1-9]|@|https?:").any()  # chiffres remplacés par 0, liens retirés
    roles = data.groupby(["langue", "projet"])["role"].nunique()
    assert (roles == 1).all(), "un projet est à la fois dans l'entraînement et dans le contrôle"
    appris, controle = (lire_messages_service(role)["cle"].tolist() for role in ("entrainement", "controle"))
    assert (len(appris), len(controle)) == (296, 72)
    assert len(ecarter_quasi_doublons(controle, appris)) == len(controle)


def test_poids_du_fichier():
    assert SORTIE.stat().st_size < 1_000_000


def test_parite_avec_la_page_web():
    if shutil.which("node") is None:
        pytest.skip("Node.js absent")
    corpus = pd.read_csv(SMS_2011, encoding="ISO-8859-1", usecols=["v2"])["v2"]
    messages = CAS + corpus.sample(400, random_state=1).tolist()
    sortie = subprocess.run(
        ["node", str(Path(__file__).with_name("web_predictions.mjs")), "modele-recent.json"],
        input=json.dumps({"messages": messages, "mots": []}),
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=60,
    )
    web = json.loads(sortie.stdout)["predictions"]
    modele, seuil, limite = charger_exporte()
    cles = [cle(m) for m in messages]
    proba = modele.predict_proba(cles)[:, 1]
    vocabulaire = modele.named_steps["tfidf"].vocabulary_
    for message, texte, p, js in zip(messages, cles, proba, web, strict=True):
        assert js["pSpam"] == pytest.approx(p, abs=1e-3), message
        connus = float(couverture([texte], vocabulaire)[0]) if texte else None
        assert js["couverture"] == (None if connus is None else pytest.approx(connus)), message
        if connus is None:
            assert js["verdict"] == "indéterminé", message
        elif abs(p - seuil) > 1e-3:
            assert js["verdict"] == ("spam" if p >= seuil else "indéterminé" if connus < limite else "ham"), message
    assert max(js["ecartPoids"] for js in web) < 1e-9
    assert np.isfinite(proba).all()
