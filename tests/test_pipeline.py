import pytest
from sklearn.metrics import f1_score, roc_auc_score

from detection import SpamDetector
from entrainnement import SpamTrainer
from pretraitement import clean_text


def test_clean_text_minuscules_mots_vides_racinisation():
    assert clean_text("WINNING the FREE prizes!!! Call 0800 now") == "win free prize call"


@pytest.fixture(scope="module")
def entrainement():
    trainer = SpamTrainer()
    X_test, y_test = trainer.train(verbose=False)
    return trainer, X_test, y_test


def test_performances_sur_le_jeu_de_test(entrainement):
    # Garde-fou de non-régression. Mesuré avec la graine 42 : F1 spam 0,939, AUC 0,985.
    trainer, X_test, y_test = entrainement
    assert f1_score(y_test, trainer.model.predict(X_test)) >= 0.90
    assert roc_auc_score(y_test, trainer.model.predict_proba(X_test)[:, 1]) >= 0.97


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
    prediction = detecteur.predict(message, confidence_threshold=0.6)
    assert prediction["is_spam"] is True
    assert prediction["label"] == "spam"


@pytest.mark.parametrize("message", [
    "Hey, are we still meeting for lunch tomorrow at noon?",
    "Ok see you later",
])
def test_message_legitime(detecteur, message):
    prediction = detecteur.predict(message, confidence_threshold=0.6)
    assert prediction["is_spam"] is False
    assert prediction["label"] == "ham"


def test_confiance_porte_sur_l_etiquette_retenue(detecteur):
    prediction = detecteur.predict("Ok see you later", confidence_threshold=0.6)
    assert prediction["confidence"] == pytest.approx(1 - prediction["spam_probability"])
    assert prediction["confidence"] > 0.5


def test_reponse_du_bot():
    from chatbot import formater_reponse

    spam = formater_reponse({"is_spam": True, "label": "spam", "confidence": 0.94})
    assert "ALERTE SPAM" in spam and "94%" in spam
    sur = formater_reponse({"is_spam": False, "label": "ham", "confidence": 0.97})
    assert "MESSAGE SÛR" in sur and "97%" in sur
