import logging
import os
import sys

from telegram import Update
from telegram.ext import Application, CallbackContext, CommandHandler, MessageHandler, filters

from detection import SpamDetector

detector = SpamDetector()
logger = logging.getLogger(__name__)


def configurer_journal():
    """Journal console + fichier bot.log (ignoré par git)."""
    logging.basicConfig(
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        level=logging.INFO,
        handlers=[
            logging.FileHandler('bot.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    # httpx journalise chaque URL de l'API Telegram, jeton compris : on le limite aux avertissements
    logging.getLogger("httpx").setLevel(logging.WARNING)


def formater_reponse(prediction):
    """Message HTML renvoyé à l'utilisateur pour une prédiction."""
    if prediction['is_spam']:
        return (
            f"🚨 <b>ALERTE SPAM DÉTECTÉE!</b>\n\n"
            f"Confiance: {prediction['confidence']:.0%}\n"
            f"Type: {prediction['label'].upper()}\n\n"
            "<i>Conseil: Ne cliquez sur aucun lien et ne répondez pas</i>"
        )
    return (
        f"✅ <b>MESSAGE SÛR</b>\n\n"
        f"Confiance: {prediction['confidence']:.0%}\n"
        f"Type: {prediction['label'].capitalize()}"
    )


async def start(update: Update, context: CallbackContext):
    """Gestion personnalisée de la commande /start"""
    try:
        user = update.effective_user
        logger.info(f"Nouvel utilisateur: {user.id}")
        await update.message.reply_html(
            f"🛡️ Bonjour {user.mention_html()}!\n"
            "Je suis votre assistant de détection de spam.\n\n"
            "Envoyez-moi n'importe quel message pour analyser sa légitimité.\n"
            "Le modèle est entraîné sur des SMS en anglais.\n"
            "Exemple : \"WINNER!! Claim your free prize now!!!\""
        )
    except Exception as e:
        logger.error(f"Erreur dans /start: {str(e)}", exc_info=True)


async def analyser_message(update: Update, context: CallbackContext):
    """Analyse d'un message texte avec un seuil de décision à 0,6"""
    try:
        texte = update.message.text
        # Le contenu des messages n'est journalisé qu'en DEBUG
        logger.info(f"Message reçu de {update.effective_user.id}")
        logger.debug(f"Texte: {texte}")

        prediction = detector.predict(texte, confidence_threshold=0.6)
        logger.debug(f"Détails prédiction: {prediction}")

        if prediction.get('error'):
            raise Exception(prediction['error'])

        await update.message.reply_html(formater_reponse(prediction), disable_web_page_preview=True)

    except Exception as e:
        logger.error(f"Erreur d'analyse: {str(e)}", exc_info=True)
        await update.message.reply_text(
            "⚠️ Une erreur technique est survenue. Veuillez réessayer plus tard."
        )


if __name__ == '__main__':
    configurer_journal()

    # Le jeton n'est jamais écrit dans le code : il vient de l'environnement
    TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not TOKEN:
        sys.exit("Variable d'environnement TELEGRAM_BOT_TOKEN manquante (voir .env.example).")

    application = Application.builder().token(TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, analyser_message))

    # run_polling arrête proprement l'application sur SIGINT / SIGTERM
    logger.info("🤖 Démarrage du bot...")
    application.run_polling(
        poll_interval=3.0,
        timeout=15,
        drop_pending_updates=True,
        allowed_updates=Update.ALL_TYPES
    )
