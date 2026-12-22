import { analyser, charger } from "./detecteur.mjs";

const $ = (id) => document.getElementById(id);
const pourcent = (valeur) => `${Math.round(valeur * 100)}\u00a0%`;
const POIDS_VISIBLE = 0.05;

function titre({ verdict }) {
  if (verdict === "spam") return "Spam probable";
  if (verdict === "ham") return "Pas de signe de spam détecté";
  return "Indéterminé";
}

function explication({ verdict, pSpam, couverture }, modele) {
  if (couverture === null) return "Aucun mot à analyser : un lien, des chiffres ou des émojis ne suffisent pas au modèle.";
  if (verdict === "indéterminé") {
    return `Le modèle ne connaît que ${pourcent(couverture)} des mots. Il a appris sur des SMS en anglais et ne se prononce pas.`;
  }
  const estimation = `Probabilité de spam estimée : ${pourcent(pSpam)}`;
  if (verdict === "spam") return `${estimation}, au-dessus du seuil de ${pourcent(modele.seuil)}.`;
  return `${estimation}, sous le seuil de ${pourcent(modele.seuil)}. Ce n'est pas une garantie.`;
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
  $("annote").replaceChildren(...morceaux);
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
  if (spam.length) phrases.push(`Poussent vers spam : ${spam.join(", ")}.`);
  if (ham.length) phrases.push(`Poussent vers légitime : ${ham.join(", ")}.`);
  $("principaux").textContent = phrases.join(" ") || "Aucun mot n'a pesé dans le calcul.";
}

function afficher(modele) {
  const texte = $("message").value;
  $("resultat").hidden = texte.trim() === "";
  if (texte.trim() === "") return;
  const resultat = analyser(texte, modele);
  $("resultat").dataset.verdict = resultat.verdict;
  $("verdict").textContent = titre(resultat);
  $("explication").textContent = explication(resultat, modele);
  document.querySelector(".jauge").hidden = resultat.verdict === "indéterminé";
  $("niveau").style.width = `${resultat.pSpam * 100}%`;
  annoter(texte, resultat.mots);
  resumer(texte, resultat.mots);
}

try {
  const reponse = await fetch("modele.json");
  if (!reponse.ok) throw new Error(`HTTP ${reponse.status}`);
  const modele = charger(await reponse.json());
  $("repere").style.left = $("libelle-seuil").style.left = `${modele.seuil * 100}%`;
  $("libelle-seuil").textContent = `seuil ${pourcent(modele.seuil)}`;
  $("message").addEventListener("input", () => afficher(modele));
  for (const bouton of document.querySelectorAll("[data-message]")) {
    bouton.addEventListener("click", () => {
      $("message").value = bouton.dataset.message;
      afficher(modele);
    });
  }
  afficher(modele);
} catch (erreur) {
  $("erreur").hidden = false;
  $("erreur").textContent = `Le modèle n'a pas pu être chargé (${erreur.message}). Rechargez la page.`;
}
