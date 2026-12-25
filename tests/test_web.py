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


def test_les_deux_langues_ont_la_meme_page():
    web = Path(__file__).resolve().parent.parent / "web"
    fr, en = ((web / nom).read_text(encoding="utf-8") for nom in ("index.html", "en/index.html"))
    for motif in (r'\bid="([^"]+)"', r'\bclass="([^"]+)"', r'--part:(\d+)%'):
        assert sorted(set(re.findall(motif, fr)) - {"insecable"}) == sorted(set(re.findall(motif, en))), motif
    exemples = [sorted(re.findall(r'data-message="([^"]+)"', page)) for page in (fr, en)]
    assert len(exemples[0]) == 6 and exemples[0] == exemples[1]
    mesures = [re.findall(r"<td>([\d.]+)%", page.replace("&nbsp;", "").replace(",", ".")) for page in (fr, en)]
    assert len(mesures[0]) == 6 and mesures[0] == mesures[1]


def test_les_deux_langues_ont_les_memes_phrases():
    if shutil.which("node") is None:
        pytest.skip("Node.js absent")
    adresse = (Path(__file__).resolve().parent.parent / "web" / "textes.mjs").as_uri()
    script = (f'import {{ TEXTES }} from "{adresse}";'
              "const cles = (o) => Object.entries(o).flatMap(([c, v]) => typeof v === 'object'"
              " ? cles(v).map((d) => c + '.' + d) : [c + ':' + typeof v]).sort();"
              "console.log(JSON.stringify([cles(TEXTES.fr), cles(TEXTES.en)]));")
    sortie = subprocess.run(["node", "--input-type=module", "-e", script],
                            capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    fr, en = json.loads(sortie.stdout)
    assert fr == en and len(fr) > 20
