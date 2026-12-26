# Détecteur de spam + chatbot Telegram

[![CI](https://github.com/yanimohellebi26/detecteur-spam/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/detecteur-spam/actions/workflows/ci.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yanimohellebi26/detecteur-spam/blob/main/demo.ipynb)

> **In English.** Is this text message spam? Two models written with scikit-learn read it in the browser and show which words weigh on the answer. On 1,012 held-out messages from the 2011 SMS Spam Collection, the first model reaches an F1 score of 0.864 on spam. An earlier version of this README announced 0.939: test messages had leaked into training, and the error is explained below. The second model learned from recent scams in English and French, but it still flags half of the real bank alerts it was tested on. [Paste a message](https://detecteur-spam.vercel.app/en/).

**Démo :** <https://detecteur-spam.vercel.app>

[![Un SMS de faux colis annoté par les deux modèles : le récent répond « spam probable », celui de 2011 « indéterminé », avec un point d'interrogation sous chaque mot qu'il ne connaît pas](page_demo.png)](https://detecteur-spam.vercel.app)

Classification **spam / ham** de messages courts par machine learning (TF-IDF + régression logistique), exposée par un **bot Telegram** et par une page web où il s'exécute dans le navigateur, à côté d'un second modèle, anglais et français, entraîné sur des arnaques récentes.

- **Essayer sans compte :** la [page de démo](https://detecteur-spam.vercel.app) classe le SMS que vous collez avec les deux modèles. Le modèle récent annote chaque mot au-dessus, celui de 2011 en dessous. Rien n'est envoyé à un serveur.
- **Voir l'analyse :** le notebook [`demo.ipynb`](demo.ipynb) s'affiche sur GitHub avec les sorties d'une exécution réelle (données, métriques, courbes, choix du seuil, erreurs du modèle). Il s'exécute aussi [dans Colab](https://colab.research.google.com/github/yanimohellebi26/detecteur-spam/blob/main/demo.ipynb), avec un compte Google.

## Résultats

Jusqu'à la section [Second modèle](#second-modèle--arnaques-récentes-anglais-et-français), tous les chiffres sont ceux du modèle de 2011, celui du bot.

Jeu de données : [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida et Gómez Hidalgo, 2011), 5 572 SMS en anglais dont 747 spams (13 %). Beaucoup de SMS y sont répétés : un seul exemplaire est gardé par texte normalisé (minuscules, lettres seules, racines), soit **5 056 SMS dont 580 spams** (11 %).
Évaluation sur 20 % de ces SMS (1 012), tirés de façon stratifiée avec la graine 42. La séparation est faite avant tout ajustement : aucun texte normalisé n'est commun aux deux parties, et le vocabulaire comme les IDF viennent du seul entraînement (deux tests le vérifient).

| Classe | Précision | Rappel | F1 | Effectif |
|---|---|---|---|---|
| ham | 0,984 | 0,980 | 0,982 | 896 |
| spam | 0,850 | 0,879 | 0,864 | 116 |

**F1 spam 0,864** · **AUC ROC 0,984** · aire précision-rappel 0,941 · exactitude 0,968, à comparer aux 0,885 qu'obtient un modèle qui répond toujours « ham ». 32 messages mal classés sur 1 012 (18 faux positifs, 14 faux négatifs).

| Matrice de confusion (seuil 0,5) | Courbe ROC |
|---|---|
| ![Matrice de confusion](confusion_matrix.png) | ![Courbe ROC](roc_curve.png) |

Le bot ne déclare un message spam que si P(spam) ≥ 0,7 : on accepte de laisser passer un peu plus de spams pour moins souvent signaler à tort un message légitime. Ce seuil est celui qui maximise le F0,5 (la précision y pèse plus que le rappel) en validation croisée répétée **sur l'entraînement** (`python choisir_seuils.py`). Le tableau montre ce que chaque seuil donne ensuite sur le jeu de test :

| Seuil | Précision spam | Rappel spam | F1 | Faux positifs | Faux négatifs |
|---|---|---|---|---|---|
| 0,5 | 0,850 | 0,879 | 0,864 | 18 | 14 |
| 0,6 | 0,900 | 0,853 | 0,876 | 11 | 17 |
| **0,7 (bot)** | **0,959** | **0,810** | **0,879** | **4** | **22** |

Tous ces chiffres sont produits par `python test_model.py` (voir [Tests](#tests)), et sont identiques avec scikit-learn 1.9.1 et 1.10.0 (les deux jobs de la CI).

### Face à des références simples

Un seul découpage de 116 spams ne dit pas si l'écart entre deux modèles est réel. `python comparer_modeles.py` les compare sur les mêmes plis (validation croisée stratifiée, 5 plis × 5 répétitions, SMS dédupliqués, TF-IDF réajusté dans chaque pli, seuil de décision par défaut de chaque modèle) :

| Modèle | F1 spam | Aire précision-rappel |
|---|---|---|
| Classe majoritaire (ham) | 0,000 ± 0,000 | 0,115 ± 0,000 |
| Règle à mots-clés (2 indices sur 5) | 0,765 ± 0,025 | 0,724 ± 0,024 |
| Naive Bayes multinomial | 0,867 ± 0,027 | 0,953 ± 0,012 |
| **SVM linéaire** | **0,923 ± 0,014** | **0,961 ± 0,011** |
| Régression logistique (projet) | 0,895 ± 0,017 | 0,952 ± 0,012 |

Moyenne ± écart-type sur les 25 plis. La règle à mots-clés déclare spam un message qui contient au moins deux de ces indices : un chiffre, *free*, *win*, *call*, *txt*.

**Conclusion :** l'apprentissage apporte un gain net sur la règle à mots-clés (+0,129 de F1), mais la régression logistique n'est pas le meilleur choix en score. Elle classe les messages aussi bien que Naive Bayes (aires précision-rappel égales à 0,001 près), et le SVM linéaire la devance sur les 25 plis (+0,029 de F1, +0,009 d'aire). Elle est gardée parce qu'elle donne directement une probabilité, dont le bot a besoin pour son seuil ; ce choix coûte un peu de performance.

### Hors du corpus de 2011

Le jeu de test vient du même corpus que l'entraînement. Sur des messages d'autres sources, sans réentraînement et avec les réglages du bot (`python evaluer_externe.py`), **le modèle s'effondre** :

| Langue | Modèle (seuil) | Rappel (smishing) | Fausses alertes | Précision | F1 | AUC | Smishing « indéterminé » | Légitimes « indéterminés » |
|---|---|---|---|---|---|---|---|---|
| anglais | TF-IDF, celui du bot (0,70) | **0,099** | 0,003 | 0,791 | 0,176 | 0,925 | 0,018 | 0,029 |
| anglais | embeddings e5-small (0,86) | 0,423 | 0,000 | 0,993 | 0,594 | 0,980 | 0,000 | 0,000 |
| français | TF-IDF, celui du bot (0,70) | **0,014** | 0,003 | 0,401 | 0,028 | 0,694 | 0,970 | 0,933 |
| français | embeddings e5-small (0,86) | 0,429 | 0,001 | 0,976 | 0,596 | 0,973 | 0,000 | 0,000 |

Le second modèle est entraîné sur les mêmes messages de 2011, en anglais seulement, mais lit chaque message à travers des embeddings multilingues. Il retrouve environ quatre arnaques sur dix dans les deux langues, sans fausses alertes supplémentaires. Il en laisse donc encore passer plus de la moitié, et le bot ne l'utilise pas.

En anglais, le bot ne signale qu'une arnaque récente sur dix et répond « pas de signe de spam » à presque toutes les autres. Les probabilités gardent un certain ordre (AUC 0,925), mais presque toutes restent sous le seuil de 0,7, réglé sur les spams de 2011. En français, il répond « indéterminé » dans plus de 9 cas sur 10, ce qui est le comportement voulu. Le bot est donc une démonstration, pas une protection contre les arnaques actuelles.

| Jeu | Source et licence | Lus | Doublons retirés | Communs avec la SMS Spam Collection | Évalués |
|---|---|---|---|---|---|
| Smishing, anglais | [Smishing-Dataset-IMC25](https://github.com/reportsmishing/Smishing-Dataset-IMC25), CC BY 4.0 | 22 035 | 8 352 | 4 | 13 679 |
| Smishing, français | le même | 1 161 | 399 | 0 | 762 |
| Légitimes, anglais | [SAMSum](https://huggingface.co/datasets/knkarthick/samsum) (partie test), CC BY-NC-ND 4.0 | 8 918 | 1 543 | 54 | 5 000 tirés au hasard |
| Légitimes, français | [88milSMS](https://hdl.handle.net/11403/comere/cmr-88milsms), CC BY 4.0 | 87 983 | 5 414 | 26 | 5 000 tirés au hasard |

À lire avec prudence :

- précision et F1 sont ramenés à 11,5 % de spams, la part du corpus d'entraînement, car les effectifs des deux sources sont arbitraires ;
- le jeu de smishing rassemble des signalements du public : quelques messages légitimes s'y trouvent sans doute, et ses liens et numéros sont masqués, ce qui peut baisser un peu le rappel ;
- les messages légitimes sont des conversations (celles de SAMSum ont été rédigées par des linguistes). Les fausses alertes sur de vrais messages de banque et d'opérateur sont mesurées [plus bas](#fausses-alertes-sur-de-vrais-messages-de-service).

### Second modèle : arnaques récentes, anglais et français

`python modele_recent.py` entraîne un second modèle (TF-IDF et régression logistique, sans racinisation) sur des arnaques signalées de 2017 à 2021, puis le mesure sur des arnaques de 2022 à 2024. La [page de démo](https://detecteur-spam.vercel.app) l'affiche à côté du modèle de 2011 ; le bot Telegram garde celui de 2011.

| Langue | Modèle | Rappel (arnaques 2022-2024) | Fausses alertes (conversations) | AUC | Arnaques « indéterminées » | Légitimes « indéterminés » |
|---|---|---|---|---|---|---|
| anglais | 2011 | 0,082 [0,064 ; 0,105] | 0,005 [0,003 ; 0,007] | 0,934 | 0,027 | 0,030 |
| anglais | **récent** | **0,743** [0,708 ; 0,775] | 0,008 [0,006 ; 0,011] | 0,976 | 0,001 | 0,024 |
| français | 2011 | 0,041 [0,011 ; 0,137] | 0,003 [0,002 ; 0,004] | 0,844 | 0,918 | 0,941 |
| français | **récent** | **0,735** [0,597 ; 0,838] | 0,002 [0,001 ; 0,004] | 0,994 | 0,000 | 0,015 |

Entre crochets, l'intervalle de Wilson à 95 %. Les chiffres du modèle de 2011 diffèrent de ceux de la section précédente parce que le jeu de test est plus petit : il ne garde que les arnaques datées de 2022 à 2024.

À l'inverse des arnaques administratives, « Hi mum, I lost my phone. This is my new number, can you send me money? » passe (0,24).

#### Fausses alertes sur de vrais messages de service

**Le modèle récent signale encore à tort la moitié des vrais messages de banque, et quatre messages d'opérateur sur cinq.** Sa première version ne connaissait que des conversations parmi les messages légitimes : elle avait appris à séparer un ton administratif d'un ton familier. Il apprend maintenant aussi sur 296 messages de service (banque, livraison, rendez-vous, codes, factures).

| Messages de service jamais appris | Évalués | Signalés à tort, avant | Signalés à tort, après | Modèle de 2011 |
|---|---|---|---|---|
| Vraies alertes de banques, anglais (ExAIS_SMS) | 137 | 105, soit 0,766 [0,689 ; 0,829] | **68**, soit **0,496** [0,414 ; 0,579] | 0,058 [0,030 ; 0,111] |
| Vrais messages d'opérateurs, anglais (ExAIS_SMS) | 143 | 118, soit 0,825 [0,755 ; 0,879] | **115**, soit **0,804** [0,732 ; 0,861] | 0,308 [0,238 ; 0,388] |
| SMS types de logiciels, français | 48 | 41, soit 0,854 [0,728 ; 0,928] | **22**, soit **0,458** [0,326 ; 0,597] | 0,021 [0,004 ; 0,109] |
| SMS types de logiciels, anglais | 24 | 22, soit 0,917 [0,742 ; 0,977] | **12**, soit **0,500** [0,314 ; 0,686] | 0,083 [0,023 ; 0,258] |

Le modèle de 2011 ne se prononce pas sur 47 % des alertes bancaires ni sur 98 % des SMS types français.

Ce que la détection y perd ou y gagne, sur les mêmes arnaques de 2022 à 2024 :

| Langue | Arnaques | Repérées, avant | Repérées, après | Conversations signalées à tort, avant | Après |
|---|---|---|---|---|---|
| anglais | 669 | 515 (0,770) | 497 (0,743) | 38 sur 4 980 | 42 sur 4 980 |
| français | 49 | 34 (0,694) | 36 (0,735) | 5 sur 4 986 | 11 sur 4 986 |

En anglais, 37 arnaques ne sont plus repérées et 19 le deviennent. Relever le seuil de l'ancien modèle n'aurait pas suffi : pour le même nombre d'arnaques repérées (497), il aurait encore signalé 102 alertes bancaires sur 137, contre 68. En français, un écart de deux arnaques sur 49 ne prouve rien.

**D'où viennent les messages.** [`messages_service.csv`](messages_service.csv) contient 368 SMS types, trouvés dans le code de logiciels libres (licences MIT, Apache 2.0, BSD ou Unlicense) : modèles d'envoi d'applications de rendez-vous ou de livraison, et alertes bancaires anonymisées qui servent à tester des lecteurs de SMS. Chaque ligne garde son projet, sa licence et l'adresse du fichier. Les chiffres y sont remplacés par des zéros et les liens retirés.

**Ce qui est mis de côté.** Chaque logiciel est en entier soit dans l'entraînement, soit dans le contrôle. La répartition vient de l'empreinte de son nom et a été fixée avant toute mesure ; un message de contrôle proche d'un message appris est retiré. Les banques anglaises de ce fichier vont toutes à l'entraînement, car le contrôle est ExAIS_SMS.

**Les réglages** viennent de l'entraînement seul (`python modele_recent.py --regler`, moyenne de trois validations croisées, chaque banque ou logiciel restant dans un seul pli). La règle : signaler à tort le moins de messages de service possible, sans perdre plus de 5 points de rappel dans une langue. Elle donne aux messages de service 20 % du poids des légitimes, et multiplie par 4 celui des arnaques françaises, qui ne sont que 62.

| Part des messages de service | Facteur, arnaques françaises | Rappel, anglais | Rappel, français | Service signalé à tort, anglais | Service signalé à tort, français |
|---|---|---|---|---|---|
| 0 | 1 | 0,867 | 0,909 | 0,902 | 0,837 |
| 0,1 | 1 | 0,844 | 0,801 | 0,456 | 0,178 |
| 0,1 | 2 | 0,843 | 0,849 | 0,449 | 0,215 |
| 0,1 | 4 | 0,844 | 0,903 | 0,442 | 0,274 |
| 0,2 | 1 | 0,828 | 0,780 | 0,321 | 0,148 |
| 0,2 | 2 | 0,831 | 0,828 | 0,325 | 0,185 |
| **0,2** | **4** | **0,830** | **0,876** | **0,324** | **0,215** |
| 0,3 | 1 | 0,811 | 0,742 | 0,242 | 0,074 |
| 0,3 | 2 | 0,814 | 0,817 | 0,242 | 0,170 |
| 0,3 | 4 | 0,809 | 0,849 | 0,238 | 0,185 |

Limites :

- [ExAIS_SMS](https://github.com/AbayomiAlli/SMS-Spam-Dataset) (Onashoga et al., 2015) rassemble des SMS reçus par 20 personnes d'une université nigériane, surtout en 2013 et 2014. Sont gardés ceux que les auteurs ont étiquetés légitimes et dont l'expéditeur est une banque ou un opérateur (liste dans `sources.py`, fixée avant de regarder les prédictions), un seul par texte préparé. Peu d'expéditeurs y reviennent souvent, avec des messages répétitifs : les intervalles sont donc trop étroits. Le dépôt ne déclare pas de licence, il ne sert qu'à la mesure.
- Parmi les messages d'opérateur, certains sont des publicités, que d'autres auraient pu étiqueter spam. Côté opérateurs, le modèle n'a appris que des reçus de paiement mobile, pas d'annonces de forfait ou de recharge, et le taux n'a presque pas bougé.
- Les SMS types ne sont pas des SMS reçus : ce sont les textes que ces logiciels envoient, parfois avec un nom d'exemple. Douze des 48 français viennent d'un même service public, rdv-insertion. Les messages d'une banque française ou d'un transporteur français n'y sont pas, faute de source libre.
- Les livraisons restent mal reconnues : 11 SMS types anglais sur 14 sont signalés à tort, 5 français sur 11. Écrits à la main, un avis de livraison (« Votre colis arrivera demain entre 9 h et 12 h. Merci de votre confiance. ») obtient encore 0,97, et une confirmation de rendez-vous chez le dentiste passe de 0,96 à 0,03.

Séparation :

| | Entraînement | Test |
|---|---|---|
| Arnaques, anglais ([IMC25](https://github.com/reportsmishing/Smishing-Dataset-IMC25)) | 1 637 (2017-2021) | 669 (2022-2024) |
| Arnaques, français (IMC25) | 62 (2017-2021) | 49 (2022-2024) |
| Spams, anglais (SMS Spam Collection) | 453 | |
| Légitimes, anglais | 3 589 (SMS Spam Collection) | 4 980 (SAMSum) |
| Messages de service, anglais ([`messages_service.csv`](messages_service.csv)) | 251 | 24, d'autres logiciels ; 280 (ExAIS_SMS) |
| Messages de service, français (le même fichier) | 45 | 48, d'autres logiciels |
| Légitimes, français ([88milSMS](https://hdl.handle.net/11403/comere/cmr-88milsms)) | 7 999 | 4 986, d'autres auteurs |

- **Dates.** Le champ `time` du jeu IMC25 est rempli à 91 %, mais contient surtout des heures ou des dates relatives (« Today 8:03 PM »). Seuls les messages dont la date donne une année servent ici ; les autres ne sont utilisés nulle part.
- **Quasi-doublons.** Une arnaque de test est retirée si elle partage au moins la moitié de ses suites de 4 caractères (indice de Jaccard ≥ 0,5) avec une arnaque d'entraînement ou une autre arnaque de test. En anglais, 971 messages uniques deviennent 669.
- **Balises.** IMC25 masque liens, numéros, dates et noms (`<URL>`, `<DATE_TIME>`…), 88milSMS d'autres éléments. Tout ce qu'une balise peut cacher est effacé partout de la même façon : liens, adresses, nombres et mots de temps comme « demain » ou *today*. Le modèle n'utilise donc ni la présence d'un lien ni celle d'un numéro.
- **Reconnaît-il seulement la source ?** Une copie entraînée sans aucun spam de 2011 doit séparer spams et légitimes de la SMS Spam Collection, qui viennent du même corpus : son AUC est de 0,954, contre environ 0,5 si elle ne reconnaissait que l'origine des messages. Ce contrôle n'existe qu'en anglais. En français, les arnaques et les légitimes viennent de deux corpus différents, et les légitimes datent de 2011.
- **Réglages.** Le seuil (0,63) est le plus bas qui laisse au plus 1 % de fausses alertes sur les conversations de chaque langue, en validation croisée sur l'entraînement. Sous 30 % de mots connus, la réponse est « indéterminé » ; un message dans une troisième langue peut passer au-dessus.

La CI réentraîne ce modèle, vérifie que `web/modele-recent.json` (407 ko) en est bien la sortie et rejoue la règle de séparation. P(spam) est la même en JavaScript et en Python à moins de 0,001 près sur plus de 400 messages.

### Correction de décembre 2026

Les versions précédentes de ce README annonçaient un F1 spam de 0,939 et une AUC de 0,985, et affirmaient que le modèle n'avait pas vu les messages de test. C'était faux :

- 129 des 1 115 messages de test, dont 30 des 149 spams, figuraient à l'identique dans l'entraînement ;
- le vocabulaire et les IDF étaient calculés sur tout le corpus, test compris ;
- le seuil du bot (0,6) avait été comparé sur le jeu de test.

Le vocabulaire est aussi devenu reproductible : il était limité aux 3 000 traits les plus fréquents, et la coupure tombait parmi des ex æquo, départagés différemment d'un processeur à l'autre. Il garde maintenant les traits présents dans au moins 3 SMS (2 741).

Une fois ces points corrigés, le F1 spam au seuil 0,5 passe de 0,939 à 0,864 et l'AUC de 0,985 à 0,984. Le jeu de test a changé lui aussi (sans doublons, il compte moins de spams répétés, plus faciles) : l'écart mesure donc l'ensemble de la correction, pas la seule fuite.

## Le bot

Le bot répond à chaque message texte par l'un de ces trois verdicts : spam, pas de signe de spam, ou indéterminé.

![Session de terminal : le bot signale un faux gain, ne voit pas de spam dans une invitation à déjeuner et ne se prononce pas sur un message en français](session_console.png)

*Mode console, même code que le bot Telegram : `python chatbot.py --local`, sans jeton ni connexion à Telegram.*

### Quand le bot ne se prononce pas

Un modèle à sac de mots donne une probabilité même quand il ne reconnaît rien : deux émojis obtiennent P(spam) = 0,16, et passaient donc pour un « message sûr ». Le verdict est maintenant « indéterminé » dans deux cas :

- le message n'a aucun mot à lire : émojis, chiffres ou lien seul ;
- le modèle ne voit pas de spam, mais connaît **moins de la moitié des mots** (liens exclus ; un mot est connu s'il est un mot vide anglais ou si sa racine est dans le vocabulaire).

Cette limite de 0,5 est la plus haute qui laisse sans réponse au plus 2 % des SMS légitimes, mesurés en validation croisée sur l'entraînement avec le vocabulaire des autres plis (`python choisir_seuils.py`) : elle en écarte 1,7 %. Sur le jeu de test, le bot répond ainsi :

| Réel | Pas de signe de spam | Indéterminé | Spam |
|---|---|---|---|
| ham (896) | 878 | 14 (1,6 %) | 4 |
| spam (116) | 21 | 1 | 94 |

La règle repère surtout les messages dans une autre langue. Elle ne détecte pas une arnaque rédigée en anglais courant : 21 spams sur 116 reçoivent encore « pas de signe de spam ».

## Fonctionnement

```text
message ──► pretraitement.clean_text ──► TF-IDF ──► régression logistique ──► P(spam) ≥ 0,7 ? assez de mots connus ?
            minuscules, lettres seules,   unigrammes      class_weight="balanced"
            mots vides NLTK, racinisation  et bigrammes,  (spams minoritaires)
            Snowball                       2 741 traits
```

- `pretraitement.py` : un seul nettoyage, partagé par l'entraînement et le bot, pour que le modèle voie en production exactement ce qu'il a vu à l'entraînement.
- `entrainnement.py` : retrait des doublons, séparation, puis pipeline scikit-learn TF-IDF + régression logistique ; sauvegarde dans `spam_model.joblib`.
- `choisir_seuils.py` : choix du seuil et de la couverture minimale du bot par validation croisée, sans lire le jeu de test.
- `detection.py` : `SpamDetector.predict(texte, confidence_threshold)` ; si `spam_model.joblib` n'existe pas, le modèle est entraîné puis sauvegardé (quelques secondes). Le modèle sérialisé n'est donc pas versionné.
- `chatbot.py` : bot [python-telegram-bot](https://python-telegram-bot.org/) v21+, en polling ; `--local` donne les mêmes réponses dans le terminal.

- `web/` : la page de démo. `exporter_web.py` écrit le vocabulaire, les IDF et les coefficients dans `web/modele.json` ; `web/detecteur.mjs` refait en JavaScript le nettoyage, la racinisation de NLTK, le TF-IDF et les règles du bot. `tests/test_web.py` compare les deux versions : mêmes racines sur tous les mots du corpus, P(spam) à moins de 0,001 près et mêmes verdicts sur plus de 1 000 messages.

### Limites

Celles du modèle de 2011 ; celles du second sont dans [sa section](#second-modèle--arnaques-récentes-anglais-et-français).

- Le modèle est entraîné sur des SMS **anglais** : il ne sait pas juger un message en français. « Gagnez 1 million € maintenant ! » reçoit le verdict « indéterminé ».
- Le corpus a été publié en 2011 : les arnaques actuelles (faux colis, faux conseillers bancaires, liens raccourcis) y sont peu représentées. « URGENT! Your account has been suspended. Call 0800 123 456 to verify your details » obtient 0,66, sous le seuil : le bot n'y voit pas de signe de spam.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Les stopwords NLTK sont téléchargés au premier lancement.

## Utilisation

```bash
# Entraîner le modèle (sinon il est entraîné au premier lancement du bot)
python entrainnement.py

# Essayer le bot dans le terminal, sans jeton
python chatbot.py --local

# Lancer le bot Telegram (jeton fourni par @BotFather)
export TELEGRAM_BOT_TOKEN=...
python chatbot.py
```

Le jeton peut aussi être placé dans un fichier `.env` (ignoré par git) sur le modèle de `.env.example`.

```bash
# Régénérer le modèle de la page web après un changement du modèle, puis l'essayer sur http://localhost:8000
python exporter_web.py    # modèle de 2011
python modele_recent.py   # modèle récent (télécharge 15 Mo de corpus)
python -m http.server -d web
```

```python
from detection import SpamDetector

SpamDetector().predict("URGENT! You have won a FREE prize, call now")
# {'is_spam': True, 'label': 'spam', 'confidence': ..., 'spam_probability': ..., 'coverage': ..., ...}
# label vaut 'spam', 'ham' ou 'indéterminé' ; ne pas lire is_spam=False comme « message sûr »
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .          # lint
pytest -q             # tests unitaires, garde-fous de performance, parité avec la page web (Node.js)
python test_model.py  # évaluation complète
python choisir_seuils.py  # réglages du bot (entraînement seul)
python comparer_modeles.py  # comparaison à des références simples
python evaluer_externe.py  # autres corpus, avec les embeddings (ajouter --sans-embeddings pour s'en passer)
```

La CI GitHub Actions (`.github/workflows/ci.yml`) lance ces commandes, sauf la dernière, sous Python 3.11 et 3.13, et réentraîne le modèle récent (`python modele_recent.py --verifier`).

`test_model.py` réentraîne le modèle, l'évalue sur le jeu de test, affiche le rapport de classification, la matrice de confusion, l'AUC et l'effet du seuil, régénère `confusion_matrix.png` et `roc_curve.png`, et écrit les messages mal classés dans `erreurs_analyse.csv`.

## Structure

```text
├── pretraitement.py      # Nettoyage du texte (partagé entraînement / détection)
├── entrainnement.py      # Entraînement du modèle (scikit-learn)
├── choisir_seuils.py    # Choix du seuil et de la couverture du bot
├── detection.py          # SpamDetector : chargement du modèle et prédiction
├── chatbot.py            # Bot Telegram (python-telegram-bot)
├── test_model.py         # Évaluation : métriques, figures, erreurs
├── comparer_modeles.py   # Comparaison à des références simples
├── evaluer_externe.py    # Évaluation sur des corpus externes récents
├── sources.py            # Téléchargement et lecture des corpus externes
├── modele_recent.py      # Second modèle : entraînement, contrôles, export
├── exporter_web.py       # Export du modèle de 2011 pour la page web
├── web/                  # Page de démo statique (le modèle tourne dans le navigateur)
├── demo.ipynb            # Démo exécutable (Colab)
├── tests/                # Tests pytest
├── spam.csv              # SMS Spam Collection
├── messages_service.csv  # Messages de service, avec leur source et leur licence
├── page_demo.png         # Capture de la page de démo
├── session_console.png   # Session du mode console
├── confusion_matrix.png  # Matrice de confusion
└── roc_curve.png         # Courbe ROC
```

## Technologies

`Python` · `scikit-learn` · `NLTK` · `pandas` · `Matplotlib` · `python-telegram-bot` · `pytest` · `GitHub Actions` · `JavaScript` · `Vercel`

## Licence

Code sous licence [MIT](LICENSE). Le jeu de données `spam.csv` (SMS Spam Collection) reste sous la licence de ses auteurs : voir sa [page sur l'UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). La police de la page, Radio Canada Big, est sous [licence OFL](web/radio-canada-big-OFL.txt).
