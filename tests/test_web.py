"""La page de démo doit donner les mêmes résultats que la version Python."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from detection import SEUIL_SPAM, SpamDetector
from entrainnement import SpamTrainer
from pretraitement import STEMMER

CAS_PARTICULIERS = [
    "",
    "😀🎉",
    "http://bit.ly/x",
    "WINNER!! Claim your free prize now http://bit.ly/x",
    "Votre compte bancaire est bloqué, cliquez sur ce lien pour confirmer votre identité",
    "FREE free Free entry, free entry",
    "See www.example.co.uk/path?a=1 and mail me at someone@example.com",
]


@pytest.fixture(scope="module")
def comparaison(tmp_path_factory):
    if shutil.which("node") is None:
        pytest.skip("Node.js absent")
    corpus = SpamTrainer().load_data(dedupliquer=False)["message"]
    messages = CAS_PARTICULIERS + corpus.sample(1000, random_state=0).tolist()
    mots = sorted(set(re.findall("[a-z]+", " ".join(corpus).lower())))
    sortie = subprocess.run(
        ["node", str(Path(__file__).with_name("web_predictions.mjs"))],
        input=json.dumps({"messages": messages, "mots": mots}),
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=60,
    )
    detecteur = SpamDetector(tmp_path_factory.mktemp("web") / "spam_model.joblib")
    return messages, mots, json.loads(sortie.stdout), [detecteur.predict(m) for m in messages]


def test_memes_racines_que_nltk(comparaison):
    _, mots, web, _ = comparaison
    differences = [(m, r, STEMMER.stem(m)) for m, r in zip(mots, web["racines"], strict=True) if r != STEMMER.stem(m)]
    assert len(mots) > 5000 and differences == []


def test_memes_probabilites_et_verdicts(comparaison):
    messages, _, web, python = comparaison
    for message, js, py in zip(messages, web["predictions"], python, strict=True):
        assert js["pSpam"] == pytest.approx(py["spam_probability"], abs=1e-3), message
        assert js["couverture"] == pytest.approx(py["coverage"]), message
        if abs(py["spam_probability"] - SEUIL_SPAM) > 1e-3:
            assert js["verdict"] == py["label"], message


def test_les_poids_affiches_expliquent_le_score(comparaison):
    _, _, web, _ = comparaison
    assert max(p["ecartPoids"] for p in web["predictions"]) < 1e-9


def test_un_message_de_quelques_mots_est_trop_court():
    if shutil.which("node") is None:
        pytest.skip("Node.js absent")
    attendus = {
        "Votre": True,
        "Votre colis est arrivé": True,
        "Votre http://exemple.fr/un-lien-avec-plusieurs-mots-dedans": True,
        "Votre colis arrivera demain matin": False,
        "http://bit.ly/x": False,  # aucun mot : la page le dit déjà
        "": False,
    }
    sortie = subprocess.run(
        ["node", str(Path(__file__).with_name("web_predictions.mjs"))],
        input=json.dumps({"messages": list(attendus), "mots": []}),
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=60,
    )
    assert dict(zip(attendus, json.loads(sortie.stdout)["courts"], strict=True)) == attendus
