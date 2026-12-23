import { analyser, charger } from "./detecteur.mjs";

const $ = (id) => document.getElementById(id);
const pourcent = (valeur) => `${Math.round(valeur * 100)}\u00a0%`;
const POIDS_VISIBLE = 0.05;
const MODELES = [
  {
    fichier: "modele-recent.json",
    nom: "Modèle récent",
    origine: "Appris sur des arnaques de 2017 à 2021, en anglais et en français",
    siSpam: "Un vrai avis de banque ou de livraison peut aussi être signalé.",
    siInconnu: "Il ne se prononce pas.",
  },
  {
    fichier: "modele.json",
    nom: "Modèle de 2011",
    origine: "Appris sur des SMS en anglais publiés en 2011",
    siSpam: "",
    siInconnu: "Il ne lit que l'anglais et ne se prononce pas.",
  },
];

function titre({ verdict }) {
  if (verdict === "spam") return "Spam probable";
  if (verdict === "ham") return "Pas de signe de spam détecté";
  return "Indéterminé";
}

function explication({ verdict, pSpam, couverture }, modele) {
  if (couverture === null) return "Aucun mot à analyser : un lien, des chiffres ou des émojis ne suffisent pas.";
  if (verdict === "indéterminé") return `Ce modèle ne connaît que ${pourcent(couverture)} des mots. ${modele.siInconnu}`;
  const estimation = `Probabilité de spam estimée : ${pourcent(pSpam)}.`;
  return `${estimation} ${verdict === "spam" ? modele.siSpam : "Ce n'est pas une garantie."}`;
}

/** Le message d'origine, chaque mot coloré selon son poids. */
function annoter(texte, mots) {
  const maximum = Math.max(...mots.map((m) => Math.abs(m.poids)), 1);
  const morceaux = [];
  let position = 0;
  for (const mot of mots) {
    morceaux.push(texte.slice(position, mot.debut));
    const contenu = texte.slice(mot.debut, mot.fin);
    position = mot.fin;
    if (Math.abs(mot.poids) >= POIDS_VISIBLE) {
      const marque = document.createElement("mark");
      marque.className = mot.poids > 0 ? "spam" : "ham";
      marque.style.setProperty("--force", (0.12 + 0.43 * Math.abs(mot.poids) / maximum).toFixed(2));
      marque.textContent = contenu;
      morceaux.push(marque);
    } else if (!mot.connu && !mot.dansLien && contenu.length > 1) {
      const inconnu = document.createElement("span");
      inconnu.className = "inconnu";
      inconnu.textContent = contenu;
      morceaux.push(inconnu);
    } else {
      morceaux.push(contenu);
    }
  }
  morceaux.push(texte.slice(position));
  return morceaux;
}

/** Les mots les plus lourds en toutes lettres : la couleur seule ne suffit pas à tous les lecteurs. */
function resumer(texte, mots) {
  const totaux = new Map();
  for (const mot of mots) {
    const cle = texte.slice(mot.debut, mot.fin).toLowerCase();
    totaux.set(cle, (totaux.get(cle) ?? 0) + mot.poids);
  }
  const tries = [...totaux].filter(([, poids]) => Math.abs(poids) >= POIDS_VISIBLE).sort((a, b) => b[1] - a[1]);
  const spam = tries.filter(([, poids]) => poids > 0).slice(0, 4).map(([mot]) => mot);
  const ham = tries.filter(([, poids]) => poids < 0).reverse().slice(0, 4).map(([mot]) => mot);
  const phrases = [];
  if (spam.length) phrases.push(`Vers spam : ${spam.join(", ")}.`);
  if (ham.length) phrases.push(`Vers légitime : ${ham.join(", ")}.`);
  return phrases.join(" ") || "Aucun mot n'a pesé dans le calcul.";
}

function creerPanneau(modele) {
  const panneau = $("panneau").content.cloneNode(true).firstElementChild;
  const q = (classe) => panneau.querySelector(`.${classe}`);
  q("nom").textContent = modele.nom;
  q("origine").textContent = modele.origine;
  q("repere").style.left = q("libelle-seuil").style.left = `${modele.seuil * 100}%`;
  q("libelle-seuil").textContent = `seuil ${pourcent(modele.seuil)}`;
  $("resultats").append(panneau);
  return (message) => {
    const resultat = analyser(message, modele);
    panneau.dataset.verdict = resultat.verdict;
    q("verdict").textContent = titre(resultat);
    q("explication").textContent = explication(resultat, modele);
    q("jauge").classList.toggle("muette", resultat.verdict === "indéterminé");
    q("niveau").style.width = `${resultat.pSpam * 100}%`;
    q("bulle").replaceChildren(...annoter(resultat.texte, resultat.mots));
    q("principaux").textContent = resumer(resultat.texte, resultat.mots);
    return `${modele.nom} : ${titre(resultat)}.`;
  };
}

try {
  const modeles = await Promise.all(MODELES.map(async (description) => {
    const reponse = await fetch(description.fichier);
    if (!reponse.ok) throw new Error(`HTTP ${reponse.status}`);
    return { ...charger(await reponse.json()), ...description };
  }));
  const panneaux = modeles.map(creerPanneau);
  const afficher = () => {
    const message = $("message").value;
    const vide = message.trim() === "";
    $("resultats").hidden = document.querySelector(".legende").hidden = vide;
    $("annonce").textContent = vide ? "" : panneaux.map((montrer) => montrer(message)).join(" ");
  };
  $("message").addEventListener("input", afficher);
  for (const bouton of document.querySelectorAll("[data-message]")) {
    bouton.addEventListener("click", () => {
      $("message").value = bouton.dataset.message;
      afficher();
    });
  }
  afficher();
} catch (erreur) {
  $("erreur").hidden = false;
  $("erreur").textContent = `Les modèles n'ont pas pu être chargés (${erreur.message}). Rechargez la page.`;
}
