import pytest
from sklearn.metrics import f1_score, roc_auc_score

from choisir_seuils import scores_seuils
from comparer_modeles import compter_indices
from detection import SEUIL_SPAM, SpamDetector
from entrainnement import SpamTrainer, creer_pipeline
from pretraitement import clean_text


def test_clean_text_minuscules_mots_vides_racinisation():
    assert clean_text("WINNING the FREE prizes!!! Call 0800 now") == "win free prize call"


@pytest.fixture(scope="module")
def entrainement():
    trainer = SpamTrainer()
    X_test, y_test = trainer.train(verbose=False)
    return trainer, X_test, y_test


def test_aucun_texte_commun_entre_entrainement_et_test():
    X_train, X_test, _, _ = SpamTrainer().split()
    assert set(X_train).isdisjoint(X_test)
    assert X_train.is_unique and X_test.is_unique


def test_vocabulaire_appris_sur_le_seul_entrainement(entrainement):
    trainer, X_test, _ = entrainement
    X_train, _, _, _ = SpamTrainer().split()
    attendu = creer_pipeline().named_steps["tfidf"].fit(X_train)
    appris = trainer.model.named_steps["tfidf"]
    assert appris.vocabulary_ == attendu.vocabulary_
    assert appris.idf_ == pytest.approx(attendu.idf_)

    mots_du_test_seul = set(" ".join(X_test).split()) - set(" ".join(X_train).split())
    assert mots_du_test_seul and mots_du_test_seul.isdisjoint(appris.vocabulary_)


def test_performances_sur_le_jeu_de_test(entrainement):
    # Garde-fou de non-régression. Mesuré sans fuite, graine 42 : F1 spam 0,868 (seuil 0,5), AUC 0,984.
    trainer, X_test, y_test = entrainement
    assert f1_score(y_test, trainer.model.predict(X_test)) >= 0.84
    assert roc_auc_score(y_test, trainer.model.predict_proba(X_test)[:, 1]) >= 0.97


def test_seuil_du_bot_choisi_sur_l_entrainement():
    # Marge : d'une version de scikit-learn à l'autre, deux seuils voisins peuvent s'échanger la tête.
    scores = scores_seuils()
    assert scores[SEUIL_SPAM] >= max(scores.values()) - 0.005


@pytest.fixture(scope="module")
def detecteur(tmp_path_factory):
    return SpamDetector(tmp_path_factory.mktemp("modele") / "spam_model.joblib")


def test_modele_entraine_puis_sauvegarde_s_il_manque(tmp_path):
    chemin = tmp_path / "spam_model.joblib"
    SpamDetector(chemin)
    assert chemin.exists()


@pytest.mark.parametrize("message", [
    "WINNER!! Claim your free prize now!!!",
    "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010",
])
def test_spam_evident(detecteur, message):
    prediction = detecteur.predict(message)
    assert prediction["is_spam"] is True
    assert prediction["label"] == "spam"


@pytest.mark.parametrize("message", [
    "Hey, are we still meeting for lunch tomorrow at noon?",
    "Ok see you later",
])
def test_message_legitime(detecteur, message):
    prediction = detecteur.predict(message)
    assert prediction["is_spam"] is False
    assert prediction["label"] == "ham"


def test_confiance_porte_sur_l_etiquette_retenue(detecteur):
    prediction = detecteur.predict("Ok see you later")
    assert prediction["confidence"] == pytest.approx(1 - prediction["spam_probability"])
    assert prediction["confidence"] > 0.5


def test_reponse_du_bot():
    from chatbot import formater_reponse

    spam = formater_reponse({"is_spam": True, "label": "spam", "confidence": 0.94})
    assert "ALERTE SPAM" in spam and "94%" in spam
    sur = formater_reponse({"is_spam": False, "label": "ham", "confidence": 0.97})
    assert "MESSAGE SÛR" in sur and "97%" in sur


@pytest.mark.parametrize("message, attendu", [
    ("Call me later", 1),
    ("Txt WIN to 80888 for a FREE prize", 4),
    ("Recall the freedom of winning", 0),  # mots entiers seulement
])
def test_regle_a_mots_cles(message, attendu):
    assert compter_indices(message) == attendu
