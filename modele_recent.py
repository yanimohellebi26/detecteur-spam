# modele_recent.py — second modèle, anglais et français, entraîné sur des arnaques de 2017 à 2021
"""Entraîne le modèle récent, l'évalue sur des arnaques plus récentes que lui et l'exporte pour la page.

    python modele_recent.py                 # entraînement, contrôles, export, comparaison au modèle de 2011
    python modele_recent.py --sans-2011     # sans la comparaison (NLTK n'est alors pas nécessaire)
    python modele_recent.py --verifier      # n'écrit rien, échoue si web/modele-recent.json n'est pas à jour
    python modele_recent.py --regler        # n'écrit rien, compare les poids des messages de service

Règle de séparation :
- arnaques : entraînement sur les signalements datés de 2017 à 2021, test sur ceux de 2022 à 2024. Un
  message dont la date ne contient pas d'année n'est utilisé nulle part ;
- quasi-doublons : une arnaque de test est retirée si elle partage au moins la moitié de ses suites de
  4 caractères (indice de Jaccard >= 0,5) avec une arnaque d'entraînement ou une autre arnaque de test ;
- légitimes : les auteurs de 88milSMS sont soit dans l'entraînement, soit dans le test. SAMSum
  (CC BY-NC-ND) ne sert qu'au test ;
- messages de service (banque, livraison, rendez-vous...) : chaque projet de messages_service.csv est soit
  dans l'entraînement, soit dans le contrôle, tiré par l'empreinte de son nom. ExAIS_SMS, sans licence, ne
  sert qu'au contrôle. Aucun réglage ne regarde le contrôle.
"""
import argparse
import functools
import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from sources import charger_88milsms, charger_exais_service, charger_samsum, charger_smishing_date

GRAINE = 42
SORTIE = Path(__file__).resolve().parent / "web" / "modele-recent.json"
SMS_2011 = Path(__file__).resolve().parent / "spam.csv"
MESSAGES_SERVICE = Path(__file__).resolve().parent / "messages_service.csv"
DERNIERE_ANNEE_ENTRAINEMENT = 2021
QUASI_DOUBLON = 0.5
LEGITIMES_FR_ENTRAINEMENT = 8000
MAX_LEGITIMES_TEST = 5000
FAUSSES_ALERTES_MAX = 0.01  # par langue, en validation croisée sur l'entraînement
PART_ECARTEE_MAX = 0.02
# Choisis en validation croisée (--regler) : la part des messages de service dans le poids des légitimes, et le
# facteur appliqué aux arnaques françaises, 26 fois moins nombreuses que les anglaises
PART_SERVICE = 0.2
FACTEUR_ARNAQUES_FR = 4
SEUILS = np.round(np.arange(0.30, 0.96, 0.01), 2)
COUVERTURES = np.round(np.arange(0.30, 0.91, 0.05), 2)

# --- Préparation du texte ------------------------------------------------------------------------
# Smishing-Dataset-IMC25 remplace liens, numéros, dates et noms par des balises (<URL>, <DATE_TIME>...),
# 88milSMS par d'autres ([_forename_]), et la SMS Spam Collection ou un message collé dans la page n'en ont
# pas. Laisser l'un ou l'autre dirait au modèle d'où vient le message. Tout ce que les balises peuvent
# cacher est donc effacé partout de la même façon. <DATE_TIME> cache aussi « today » ou « demain » :
# ces mots sont effacés eux aussi, sinon leur présence désignerait un message légitime.
BALISES = re.compile(r"<[A-Za-z_]+>|\[_[A-Za-z_]+_\]")
TEMPS = (
    "today tonight tomorrow yesterday now daily weekly monthly second seconds minute minutes min mins hour hours hr "
    "hrs day days week weeks weekend month months year years morning afternoon evening night midnight noon am pm "
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun "
    "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep sept oct nov dec "
    "demain hier maintenant seconde secondes heure heures jour jours journee semaine semaines mois an ans annee annees "
    "matin midi soir soiree nuit minuit lundi mardi mercredi jeudi vendredi samedi dimanche "
    "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre "
    "one two three four five six seven eight nine ten "
    "deux trois quatre cinq sept huit neuf dix"
).split()
EFFACES = [
    re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+"),
    re.compile(r"(?:https?:|www\.)[^ \t\r\n]*"),
    re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|co|uk|fr|ly|info|biz|io|mobi)\b(?:/[^ \t\r\n]*)?",
               re.ASCII),
    re.compile(r"\[(?:link|url|lien)\]"),
    re.compile(r"[a-z0-9]*[0-9][a-z0-9]*"),
    re.compile(r"\baujourd.?hui\b", re.ASCII),
    re.compile(r"\b(?:" + "|".join(TEMPS) + r")\b", re.ASCII),
]
MOT = r"[a-z]{2,}"


@functools.cache
def plier(caractere):
    """Minuscule sans accent, si elle tient en un caractère : les positions dans le message sont gardées."""
    nu = "".join(c for c in unicodedata.normalize("NFD", caractere) if unicodedata.category(c) != "Mn").lower()
    return nu if len(nu) == 1 else caractere


def preparer(texte):
    """Texte en minuscules sans accents, où balises, liens, nombres et mots de temps sont des espaces."""
    texte = BALISES.sub(lambda m: " " * len(m[0]), unicodedata.normalize("NFC", texte))
    texte = "".join(map(plier, texte))
    for motif in EFFACES:
        texte = motif.sub(lambda m: " " * len(m[0]), texte)
    return texte


def mots(texte):
    return re.findall(MOT, preparer(texte))


def cle(texte):
    return " ".join(mots(texte))


# --- Données -------------------------------------------------------------------------------------
def ecarter_quasi_doublons(candidats, references, seuil=QUASI_DOUBLON):
    """Indices des candidats à garder : aucun n'est proche d'une référence ni d'un candidat déjà gardé.

    Proche : indice de Jaccard >= seuil entre les ensembles de suites de 4 caractères des textes préparés.
    """
    candidats, references = list(candidats), list(references)
    if not candidats:
        return []
    X = CountVectorizer(analyzer="char", ngram_range=(4, 4), binary=True, dtype=np.int32).fit_transform(
        [f"  {t}  " for t in references + candidats])
    tailles = np.asarray(X.sum(axis=1)).ravel()
    n = len(references)
    retenus = np.zeros(len(tailles), dtype=bool)
    retenus[:n] = True
    for debut in range(n, len(tailles), 500):
        bloc = np.arange(debut, min(debut + 500, len(tailles)))
        communs = (X[bloc] @ X.T).toarray()
        jaccard = communs / (tailles[bloc][:, None] + tailles[None, :] - communs)
        for ligne, i in enumerate(bloc):
            retenus[i] = not (jaccard[ligne, :i][retenus[:i]] >= seuil).any()
    return np.flatnonzero(retenus[n:]).tolist()


def tableau(messages, spam, langue, source, annee=None):
    data = pd.DataFrame({"message": list(messages), "annee": None if annee is None else list(annee)})
    data["cle"] = data["message"].map(cle)
    data = data[data["cle"] != ""].drop_duplicates("cle")
    return data.assign(spam=spam, langue=langue, source=source)


def lire_messages_service(role):
    """Modèles de SMS de service publiés dans des logiciels libres, pour un rôle : entrainement ou controle."""
    data = pd.read_csv(MESSAGES_SERVICE)
    data = data[data["role"] == role]
    data = data.assign(cle=data["message"].map(cle), spam=0, annee=None, source="service")
    # Les messages d'une même banque sont dans un même dossier du projet : ils restent ensemble dans un pli
    data["groupe"] = data["projet"] + "/" + data["url"].str.split("/").str[-2]
    return data[["message", "annee", "cle", "spam", "langue", "source", "groupe"]]


def charger_jeux():
    """Entraînement, test (arnaques et légitimes de sources ou d'auteurs différents) et bilan des effectifs."""
    train, test, bilan = [], [], {}
    for langue, code in (("anglais", "English"), ("français", "French")):
        arnaques = charger_smishing_date(code)
        ancien = arnaques["annee"] <= DERNIERE_ANNEE_ENTRAINEMENT
        a_train = tableau(arnaques.loc[ancien, "message"], 1, langue, "IMC25", arnaques.loc[ancien, "annee"])
        a_test = tableau(arnaques.loc[~ancien, "message"], 1, langue, "IMC25", arnaques.loc[~ancien, "annee"])
        uniques = len(a_test)
        a_test = a_test.iloc[ecarter_quasi_doublons(a_test["cle"], a_train["cle"])]
        bilan[langue] = {"dates_train": int(ancien.sum()), "train": len(a_train), "dates_test": int((~ancien).sum()),
                         "uniques_test": uniques, "test": len(a_test)}
        train.append(a_train)
        test.append(a_test)

    # SMS Spam Collection : spams et légitimes d'une même source, 20 % gardés pour le contrôle de la source
    sms = pd.read_csv(SMS_2011, encoding="ISO-8859-1", usecols=["v1", "v2"])
    sms["v2"] = sms["v2"].map(html.unescape)
    corpus = pd.concat([tableau(sms.loc[sms["v1"] == nom, "v2"], y, "anglais", "SMS 2011")
                        for nom, y in (("ham", 0), ("spam", 1))]).drop_duplicates("cle").reset_index(drop=True)
    sms_train, sms_test = train_test_split(corpus, test_size=0.2, stratify=corpus["spam"], random_state=GRAINE)
    train.append(sms_train)

    milsms = charger_88milsms(avec_auteur=True)
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=GRAINE).split(milsms, groups=milsms["auteur"]))
    for indices, maximum, jeu in ((a, LEGITIMES_FR_ENTRAINEMENT, train), (b, MAX_LEGITIMES_TEST, test)):
        legitimes = tableau(milsms["message"].iloc[indices], 0, "français", "88milSMS")
        jeu.append(legitimes.sample(min(maximum, len(legitimes)), random_state=GRAINE))
    samsum = tableau(charger_samsum().dropna(), 0, "anglais", "SAMSum")
    test.append(samsum.sample(min(MAX_LEGITIMES_TEST, len(samsum)), random_state=GRAINE))

    train.append(lire_messages_service("entrainement"))
    train = pd.concat(train).drop_duplicates("cle").reset_index(drop=True)
    test = pd.concat(test).drop_duplicates("cle")
    test = test[~test["cle"].isin(train["cle"])].reset_index(drop=True)
    sms_test = sms_test[~sms_test["cle"].isin(train["cle"])].reset_index(drop=True)
    return train, test, sms_test, bilan


def charger_service():
    """Messages de service jamais vus à l'entraînement : vrais SMS d'ExAIS, puis modèles de SMS mis de côté."""
    sms = charger_exais_service()
    recus = [tableau(sms.loc[sms["genre"] == genre, "message"], 0, "anglais", genre)
             for genre in ("banque", "opérateur")]
    modeles = lire_messages_service("controle")
    modeles["source"] = "modèles de SMS, " + modeles["langue"]
    return pd.concat([*recus, modeles.sort_values("source", ascending=False, kind="stable")]).drop_duplicates(
        "cle").reset_index(drop=True)


# --- Modèle --------------------------------------------------------------------------------------
def creer_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=MOT, ngram_range=(1, 2), min_df=3)),
        ("clf", LogisticRegression(max_iter=2000)),
    ])


def poids(data, part_service=PART_SERVICE, facteur_fr=FACTEUR_ARNAQUES_FR):
    """Même poids total pour chaque couple langue-étiquette : écrire en français n'est pas un indice.

    Deux corrections : parmi les légitimes de chaque langue, les messages de service comptent pour part_service
    du total, sans quoi les conversations les noieraient ; les arnaques françaises sont multipliées par facteur_fr.
    """
    service = data["source"] == "service"
    groupes = data.groupby(["langue", "spam", service])["cle"]
    parts = np.where(data["spam"] == 1, 1, np.where(service, part_service, 1 - part_service))
    parts = parts * np.where((data["spam"] == 1) & (data["langue"] == "français"), facteur_fr, 1)
    return (len(data) / 4 * parts / groupes.transform("size")).to_numpy()


def ajuster(data, **reglages):
    return creer_pipeline().fit(data["cle"], data["spam"], clf__sample_weight=poids(data, **reglages))


def couverture(textes, vocabulaire):
    """Part des mots connus du modèle, pour des textes préparés et non vides."""
    return np.array([np.mean([m in vocabulaire for m in t.split()]) for t in textes])


def valider(train, graine=GRAINE, **reglages):
    """Probabilité et couverture de chaque message d'entraînement, données par un modèle qui ne l'a pas vu.

    Les messages de service d'un même groupe (une banque, un logiciel) sont toujours dans le même pli.
    """
    plis = np.zeros(len(train), dtype=int)
    strates = train["langue"] + train["spam"].astype(str) + train["source"]
    decoupe = StratifiedKFold(5, shuffle=True, random_state=graine)
    for k, (_, b) in enumerate(decoupe.split(train, strates)):
        plis[b] = k
    service = (train["source"] == "service").to_numpy()
    groupes = np.random.RandomState(graine).permutation(sorted(train.loc[service, "groupe"].unique()))
    plis[service] = train.loc[service, "groupe"].map({g: i % 5 for i, g in enumerate(groupes)})

    proba, connus = np.zeros(len(train)), np.zeros(len(train))
    for k in range(5):
        b = plis == k
        modele = ajuster(train[~b], **reglages)
        proba[b] = modele.predict_proba(train["cle"][b])[:, 1]
        connus[b] = couverture(train["cle"][b], modele.named_steps["tfidf"].vocabulary_)
    return proba, connus


def choisir_seuil(train, proba):
    """Le seuil le plus bas qui laisse au plus 1 % de fausses alertes sur les conversations de chaque langue."""
    conversations = [masque(train, langue, 0) for langue in ("anglais", "français")]
    return next(s for s in SEUILS if all((proba[m] >= s).mean() <= FAUSSES_ALERTES_MAX for m in conversations))


def masque(train, langue, spam, service=False):
    return ((train["langue"] == langue) & (train["spam"] == spam)
            & ((train["source"] == "service") == service)).to_numpy()


def choisir_reglages(train):
    """Seuil et couverture minimale, par validation croisée sur l'entraînement.

    Couverture : la plus haute qui laisse sans réponse au plus 2 % des conversations de chaque langue.
    """
    proba, connus = valider(train)
    conversations = [masque(train, langue, 0) for langue in ("anglais", "français")]
    limite = max(c for c in COUVERTURES if all((connus[m] < c).mean() <= PART_ECARTEE_MAX for m in conversations))
    return float(choisir_seuil(train, proba)), float(limite)


def regler(train):
    """Compare les poids en validation croisée, sur le seul entraînement, en moyenne sur trois découpages.

    Règle : le moins de messages de service signalés à tort, sans perdre plus de 5 points de rappel sur les
    arnaques d'une langue par rapport à un modèle qui n'a vu aucun message de service.
    """
    print("\n| Part des messages de service | Facteur, arnaques françaises | Rappel, anglais | Rappel, français "
          "| Service signalé à tort, anglais | Service signalé à tort, français |")
    print("|---|---|---|---|---|---|")
    arnaques = (train["source"] == "IMC25").to_numpy()
    langues = ("anglais", "français")
    colonnes = [masque(train, langue, 1) & arnaques for langue in langues]
    colonnes += [masque(train, langue, 0, service=True) for langue in langues]
    for part, facteur in [(0, 1)] + [(p, f) for p in (0.1, 0.2, 0.3) for f in (1, 2, 4)]:
        taux = []
        for graine in (GRAINE, 1, 2):
            proba, _ = valider(train, graine, part_service=max(part, 1e-9), facteur_fr=facteur)
            seuil = choisir_seuil(train, proba)
            taux.append([(proba[m] >= seuil).mean() for m in colonnes])
        print(f"| {part} | {facteur} | " + " | ".join(map(fr, np.mean(taux, axis=0))) + " |")


def exporter(modele, seuil, limite):
    tfidf, clf = modele.named_steps["tfidf"], modele.named_steps["clf"]
    return {
        "preparation": "recent",
        "seuil": seuil,
        "couverture_min": limite,
        "constante": round(float(clf.intercept_[0]), 4),
        "mots_vides": [],
        "mots_effaces": TEMPS,
        "traits": {t: [round(float(tfidf.idf_[i]), 4), round(float(clf.coef_[0][i]), 4)]
                   for t, i in sorted(tfidf.vocabulary_.items())},
    }


def charger_exporte(chemin=SORTIE):
    """Le modèle publié, reconstruit avec scikit-learn : pipeline, seuil, couverture minimale."""
    contenu = json.loads(Path(chemin).read_text(encoding="utf-8"))
    traits = contenu["traits"]
    tfidf = TfidfVectorizer(token_pattern=MOT, ngram_range=(1, 2), vocabulary={t: i for i, t in enumerate(traits)})
    tfidf.idf_ = np.array([idf for idf, _ in traits.values()])
    clf = LogisticRegression()
    clf.classes_ = np.array([0, 1])
    clf.coef_ = np.array([[coef for _, coef in traits.values()]])
    clf.intercept_ = np.array([contenu["constante"]])
    return Pipeline([("tfidf", tfidf), ("clf", clf)]), contenu["seuil"], contenu["couverture_min"]


# --- Mesures -------------------------------------------------------------------------------------
def fr(valeur):
    return f"{valeur:.3f}".replace(".", ",")


def intervalle(k, n, z=1.96):
    """Intervalle de Wilson à 95 % d'une proportion."""
    p, d = k / n, 1 + z * z / n
    centre, demi = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{fr(k / n)} [{fr(centre - demi)} ; {fr(centre + demi)}]"


def verdicts_recents(modele, seuil, limite, data):
    p = modele.predict_proba(data["cle"])[:, 1]
    connus = couverture(data["cle"], modele.named_steps["tfidf"].vocabulary_)
    return p, np.where(p >= seuil, "spam", np.where(connus < limite, "indéterminé", "ham"))


def verdicts_2011(data):
    from detection import SpamDetector

    detecteur = SpamDetector()
    resultats = [detecteur.predict(m) for m in data["message"]]
    return np.array([r["spam_probability"] for r in resultats]), np.array([r["label"] for r in resultats])


def comparer(test, resultats):
    print("\n| Langue | Modèle | Rappel (arnaques 2022-2024) | Fausses alertes | AUC "
          "| Arnaques indéterminées | Légitimes indéterminés |")
    print("|---|---|---|---|---|---|---|")
    for langue in ("anglais", "français"):
        ici = (test["langue"] == langue).to_numpy()
        spam = (test["spam"] == 1).to_numpy()
        for nom, (p, verdict) in resultats.items():
            s, h = verdict[ici & spam], verdict[ici & ~spam]
            print(f"| {langue} | {nom} | {intervalle((s == 'spam').sum(), len(s))} "
                  f"| {intervalle((h == 'spam').sum(), len(h))} | {fr(roc_auc_score(spam[ici], p[ici]))} "
                  f"| {fr((s == 'indéterminé').mean())} | {fr((h == 'indéterminé').mean())} |")


def comparer_service(service, resultats):
    print("\n| Messages de service | Modèle | Évalués | Signalés à tort | Indéterminés |")
    print("|---|---|---|---|---|")
    for genre in service["source"].unique():
        ici = (service["source"] == genre).to_numpy()
        for nom, (_, verdict) in resultats.items():
            v = verdict[ici]
            print(f"| {genre} | {nom} | {len(v)} | {intervalle((v == 'spam').sum(), len(v))} "
                  f"| {fr((v == 'indéterminé').mean())} |")


def controler_source(train, sms_test):
    """Le modèle lit-il le contenu, ou reconnaît-il le corpus d'origine ?

    Une copie est entraînée sans aucun spam de 2011, puis doit séparer les spams et les légitimes de 2011,
    qui viennent du même corpus. Si elle ne reconnaissait que la source, son AUC serait d'environ 0,5.
    """
    sans = ajuster(train[~((train["source"] == "SMS 2011") & (train["spam"] == 1))])
    return roc_auc_score(sms_test["spam"], sans.predict_proba(sms_test["cle"])[:, 1])


def main():
    parser = argparse.ArgumentParser(description="Second modèle, anglais et français")
    parser.add_argument("--sans-2011", action="store_true", help="ne compare pas au modèle de 2011")
    parser.add_argument("--verifier", action="store_true", help="n'écrit pas le modèle, vérifie qu'il est à jour")
    parser.add_argument("--regler", action="store_true", help="compare les poids des messages de service")
    args = parser.parse_args()

    train, test, sms_test, bilan = charger_jeux()
    print(train.groupby(["langue", "source", "spam"]).size().to_string())
    print(test.groupby(["langue", "source", "spam"]).size().to_string())
    for langue, b in bilan.items():
        print(f"{langue} : {b['dates_train']} arnaques de 2017-2021, {b['train']} uniques ; {b['dates_test']} de "
              f"2022-2024, {b['uniques_test']} uniques, {b['test']} sans quasi-doublon")

    if args.regler:
        return regler(train)

    seuil, limite = choisir_reglages(train)
    modele = ajuster(train)
    contenu = exporter(modele, seuil, limite)
    texte = json.dumps(contenu, ensure_ascii=False, separators=(",", ":")) + "\n"
    print(f"\nseuil {seuil}, couverture minimale {limite}, {len(contenu['traits'])} traits, {len(texte) / 1000:.0f} ko")
    if args.verifier:
        publie = json.loads(SORTIE.read_text(encoding="utf-8"))
        assert publie["traits"].keys() == contenu["traits"].keys(), "vocabulaire différent : relancer modele_recent.py"
        assert (publie["seuil"], publie["couverture_min"]) == (seuil, limite), "réglages différents"
        ecart = max(abs(a - b) for t in contenu["traits"] for a, b in zip(publie["traits"][t], contenu["traits"][t],
                                                                         strict=True))
        assert ecart < 0.01, f"coefficients différents ({ecart})"
        print("web/modele-recent.json est à jour")
    else:
        SORTIE.write_text(texte, encoding="utf-8")

    resultats = {} if args.sans_2011 else {"2011": verdicts_2011(test)}
    resultats["récent"] = verdicts_recents(modele, seuil, limite, test)
    comparer(test, resultats)

    service = charger_service()
    resultats = {} if args.sans_2011 else {"2011": verdicts_2011(service)}
    resultats["récent"] = verdicts_recents(modele, seuil, limite, service)
    comparer_service(service, resultats)

    print(f"\nContrôle de la source : AUC {fr(controler_source(train, sms_test))} sur le corpus de 2011, "
          f"sans aucun spam de 2011 à l'entraînement")
    noms, coefs = modele.named_steps["tfidf"].get_feature_names_out(), modele.named_steps["clf"].coef_[0]
    ordre = coefs.argsort()
    print("vers spam :", ", ".join(noms[ordre[::-1][:40]]))
    print("vers légitime :", ", ".join(noms[ordre[:40]]))


if __name__ == '__main__':
    with threadpool_limits(2):  # sur des matrices creuses, plus de fils ralentissent le calcul
        main()
