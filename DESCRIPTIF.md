# AI-Powered Spam Detector with Telegram Bot

## Description

An intelligent spam detection system that combines machine learning with a live Telegram bot interface. Users can send any message to the bot and receive an instant verdict — spam, no sign of spam, or undetermined — backed by a logistic regression model trained on a labelled SMS dataset.

## What it brings

Spam filtering is one of the most practical and ubiquitous applications of NLP. This project demonstrates the full pipeline from raw data to a deployed, interactive bot: cleaning and vectorising text, training and evaluating a classifier, and wrapping it in a real-time messaging interface that anyone can try without technical knowledge.

## How it works

Messages are cleaned (lowercasing, stopword removal, Snowball stemming) and converted into TF-IDF features (unigrams and bigrams). Duplicate messages are removed first, then a class-balanced logistic regression is trained and evaluated on a stratified 20 % hold-out split: spam F1 0.864, ROC AUC 0.984 (reproducible with `python test_model.py`). The Telegram bot loads the serialised model at startup (training it first if it is missing) and classifies each incoming message with a 0.7 decision threshold, chosen by cross-validation on the training split. When too few words are known to the model (another language, a bare link, emojis), it answers "undetermined" instead of calling the message safe.

The demo page also runs a second model, trained on English and French scams reported from 2017 to 2021. On scams from 2022 to 2024 it catches 74% in English and 73% in French (49 messages), against 8% and 4% for the 2011 model. Its weak point is service messages: it wrongly flags 68 of 137 real bank alerts (ExAIS_SMS, Nigeria) and 22 of 48 French message templates. Before it learned from 296 service messages taken from open-source software, those counts were 105 and 41. The page is available in French and English.

## Status

✅ Complete — model trained and evaluated, tests and CI in place. The model can be tried without an account at https://detecteur-spam.vercel.app, where it runs entirely in the browser. The bot itself runs locally with your own Telegram token; it has no public instance.

## Tech Stack

`Python` · `scikit-learn` · `TF-IDF` · `Telegram Bot API` · `Pandas` · `Matplotlib`
