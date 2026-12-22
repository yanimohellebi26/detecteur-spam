# AI Spam Detector with Telegram Bot

## Tagline
ML spam classifier with TF-IDF + Logistic Regression served through a Telegram bot.

## Description
A complete machine learning pipeline for spam detection — from raw text preprocessing (stemming, stopword removal) through TF-IDF vectorization and logistic regression training, to real-time inference via a Telegram bot. Evaluated on a stratified hold-out split of the de-duplicated SMS Spam Collection (spam F1 0.864, ROC AUC 0.984), with confusion matrix, ROC curve and an adjustable decision threshold.

## Motivation
Demonstrating the full ML lifecycle: data preprocessing → feature engineering → model training → evaluation → real-time deployment via a messaging platform.

## Tech Stack
- **Language**: Python
- **ML**: scikit-learn, TF-IDF, Logistic Regression, NLTK
- **Deployment**: Telegram Bot API
- **Data**: Pandas, Matplotlib
- **Serialization**: joblib

## Key Features
- TF-IDF vectorization + logistic regression classifier
- Adjustable confidence threshold for spam detection sensitivity
- Real-time Telegram bot with contextual responses
- Model evaluation with confusion matrix and ROC curve
- Text preprocessing pipeline: stemming, stopword removal, tokenization

## Skills Demonstrated
- End-to-end ML pipeline development
- NLP text preprocessing and feature engineering
- Model evaluation and metrics analysis
- Bot development and API integration
- Real-time ML inference deployment

## Category
`AI/ML` · `NLP` · `Bot` · `Full Pipeline`

## Status
Complete

## Complexity
⭐⭐⭐ Intermediate

## Links
- Demo: https://detecteur-spam.vercel.app
- GitHub: https://github.com/yanimohellebi26/detecteur-spam
