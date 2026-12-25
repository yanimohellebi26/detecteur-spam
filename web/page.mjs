import { analyser, charger, MOTS_MIN, tropCourt } from "./detecteur.mjs";
import { TEXTES } from "./textes.mjs";

const $ = (id) => document.getElementById(id);
const T = TEXTES[document.documentElement.lang];
const POIDS_VISIBLE = 0.05;
const SIGNES = { spam: "signe-spam", ham: "signe-ham", "indéterminé": "signe-doute", court: "signe-doute" };
const LECTEURS = [
  { fichier: "modele-recent.json", place: "lecteur-recent", cote: "haut", ...T.recent },
  { fichier: "modele.json", place: "lecteur-2011", cote: "bas", ...T[2011] },
];

/** Les marques d'un modèle sur les mots affichés. Les deux modèles ne découpent pas le texte pareil
 * (« régler » donne « r » et « gler » en 2011) : leurs morceaux sont regroupés par mot entier. */
function marquer({ mots }, cadres) {
  const marques = cadres.map(({ debut, fin }) => {
    const morceaux = mots.filter((m) => m.debut < fin && m.fin > debut);
    return {
      poids: morceaux.reduce((somme, m) => somme + m.poids, 0),
      inconnu: morceaux.some((m) => !m.connu && !m.dansLien && m.fin - m.debut > 1),
    };
  });
  const maximum = Math.max(...marques.map((m) => Math.abs(m.poids)), 1);
  return marques.map(({ poids, inconnu }) => {
    if (Math.abs(poids) >= POIDS_VISIBLE) return { type: poids > 0 ? "spam" : "ham", force: Math.abs(poids) / maximum };
    return inconnu ? { type: "inconnu", force: 0 } : null;
  });
}

/** Le SMS dans sa bulle, chaque mot annoté au-dessus et en dessous. */
function annoter(texte, resultats) {
  const cadres = [...texte.matchAll(/[\p{L}\p{M}]+/gu)].map((m) => ({ debut: m.index, fin: m.index + m[0].length }));
  const marques = resultats.map((resultat) => marquer(resultat, cadres));
  const noeuds = [];
  let position = 0;
  cadres.forEach(({ debut, fin }, i) => {
    noeuds.push(texte.slice(position, debut));
    position = fin;
    const mot = document.createElement("span");
    mot.className = "mot";
    mot.style.setProperty("--rang", Math.min(i, 40));
    mot.textContent = texte.slice(debut, fin);
    LECTEURS.forEach(({ cote }, j) => {
      const marque = marques[j][i];
      if (!marque) return;
      mot.dataset[cote] = marque.type;
      mot.style.setProperty(`--${cote}`, marque.force.toFixed(2));
    });
    noeuds.push(mot);
  });
  noeuds.push(texte.slice(position));
  return noeuds;
}

/** Les mots les plus lourds en toutes lettres : les marques seules ne suffisent pas à tous les lecteurs. */
function resumer({ texte, mots }) {
  const totaux = new Map();
  for (const mot of mots) {
    const cle = texte.slice(mot.debut, mot.fin).toLowerCase();
    totaux.set(cle, (totaux.get(cle) ?? 0) + mot.poids);
  }
  const tries = [...totaux].filter(([, poids]) => Math.abs(poids) >= POIDS_VISIBLE).sort((a, b) => b[1] - a[1]);
  const spam = tries.filter(([, poids]) => poids > 0).slice(0, 4).map(([mot]) => mot);
  const ham = tries.filter(([, poids]) => poids < 0).reverse().slice(0, 4).map(([mot]) => mot);
  const phrases = [];
  if (spam.length) phrases.push(T.versSpam(spam.join(", ")));
  if (ham.length) phrases.push(T.versHam(ham.join(", ")));
  return phrases.join(" ");
}

/** Ce que montre la jauge : la probabilité, ou la part de mots connus quand c'est elle qui empêche de répondre. */
function mesurer({ verdict, pSpam, couverture }, modele) {
  if (verdict === "court") return { chiffre: T.minimumDeMots(MOTS_MIN), niveau: 0, repere: 0 };
  if (couverture === null) return { chiffre: T.aucunMot, niveau: 0, repere: modele.couverture_min };
  if (verdict === "indéterminé") {
    return {
      chiffre: T.motsConnus(T.pourcent(couverture), T.pourcent(modele.couverture_min)),
      niveau: couverture, repere: modele.couverture_min,
    };
  }
  return { chiffre: T.probabilite(T.pourcent(pSpam), T.pourcent(modele.seuil)), niveau: pSpam, repere: modele.seuil };
}

function raisons(resultat, modele) {
  if (resultat.verdict === "court") return T.siCourt;
  if (resultat.couverture === null) return T.siSansMot;
  if (resultat.verdict === "indéterminé") return modele.siInconnu;
  const reserve = resultat.verdict === "spam" ? modele.siSpam : T.siHam;
  return `${resumer(resultat)} ${reserve}`.trim();
}

function installer(lecteur) {
  const bloc = $(lecteur.place);
  bloc.append($("modele-lecteur").content.cloneNode(true));
  const origine = document.createElement("span");
  origine.textContent = `, ${lecteur.origine}`;
  bloc.querySelector(".nom").append(lecteur.nom, origine);
  return (resultat, modele) => {
    const q = (classe) => bloc.querySelector(`.${classe}`);
    const { chiffre, niveau, repere } = mesurer(resultat, modele);
    bloc.dataset.verdict = resultat.verdict;
    bloc.querySelector("use").setAttribute("href", `#${SIGNES[resultat.verdict]}`);
    q("verdict").textContent = T.titres[resultat.verdict];
    q("chiffre").textContent = chiffre;
    q("jauge").hidden = resultat.couverture === null || resultat.verdict === "court";
    q("niveau").style.width = `${niveau * 100}%`;
    q("repere").style.left = `${repere * 100}%`;
    q("raisons").textContent = raisons(resultat, modele);
  };
}

function signe(verdict, nom) {
  const boite = document.createElement("span");
  boite.className = "avis";
  boite.dataset.verdict = verdict;
  boite.innerHTML = `<svg aria-hidden="true"><use href="#${SIGNES[verdict]}"/></svg><span class="hors-ecran"></span>`;
  boite.lastElementChild.textContent = T.avis(nom, T.titres[verdict]);
  return boite;
}

const montrer = LECTEURS.map(installer);
const boutons = [...document.querySelectorAll("[data-message]")];
for (const bouton of boutons) {
  const nom = document.createElement("span");
  nom.className = "titre";
  nom.textContent = bouton.textContent;
  const apercu = document.createElement("span");
  apercu.className = "apercu";
  apercu.textContent = bouton.dataset.message;
  apercu.lang = bouton.dataset.langue;
  bouton.replaceChildren(nom, apercu);
  bouton.disabled = true;
}

try {
  const modeles = await Promise.all(LECTEURS.map(async (lecteur) => {
    const reponse = await fetch(new URL(lecteur.fichier, import.meta.url));
    if (!reponse.ok) throw new Error(`HTTP ${reponse.status}`);
    return { ...charger(await reponse.json()), ...lecteur };
  }));
  // Trop court : ni verdict, ni probabilité, ni poids affichés sur les mots.
  const lire = (texte) => modeles.map((modele) => {
    const resultat = analyser(texte, modele);
    return tropCourt(texte) ? { ...resultat, verdict: "court", mots: [] } : resultat;
  });
  let choisi = boutons[0];

  const afficher = (anime) => {
    const saisi = $("message").value.normalize("NFC").trim();
    const texte = saisi || choisi.dataset.message;
    const resultats = lire(texte);
    resultats.forEach((resultat, i) => montrer[i](resultat, modeles[i]));
    $("sms").replaceChildren(...annoter(texte, resultats));
    $("sms").parentElement.dataset.longueur = texte.length > 240 ? "longue" : texte.length > 110 ? "moyenne" : "courte";
    $("sms").classList.toggle("anime", anime);
    if (saisi) $("sms").removeAttribute("lang");
    else $("sms").lang = choisi.dataset.langue;
    $("objet").textContent = saisi ? T.votreMessage : choisi.querySelector(".titre").textContent;
    $("accord").textContent = resultats[0].verdict === "court"
      ? T.collerEntier
      : resultats[0].verdict === resultats[1].verdict ? T.accord : T.desaccord;
    $("annonce").textContent = LECTEURS.map(({ nom }, i) => T.avis(nom, T.titres[resultats[i].verdict])).join(" ");
    $("effacer").hidden = $("message").value === "";
    for (const bouton of boutons) bouton.setAttribute("aria-pressed", String(!saisi && bouton === choisi));
  };

  for (const bouton of boutons) {
    const avis = lire(bouton.dataset.message).map(({ verdict }, i) => signe(verdict, LECTEURS[i].nom));
    bouton.append(...avis);
    bouton.disabled = false;
    bouton.addEventListener("click", () => {
      choisi = bouton;
      $("message").value = "";
      afficher(true);
    });
  }
  $("message").addEventListener("input", () => afficher(false));
  $("effacer").addEventListener("click", () => {
    $("message").value = "";
    afficher(false);
    $("message").focus();
  });
  // Le message en cours suit le visiteur quand il change de langue, sans quitter son navigateur.
  $("langue").addEventListener("click", () => {
    sessionStorage.setItem("message", JSON.stringify({ saisi: $("message").value, exemple: choisi.dataset.message }));
  });
  const suivi = JSON.parse(sessionStorage.getItem("message") ?? "null");
  sessionStorage.removeItem("message");
  if (suivi) {
    choisi = boutons.find((bouton) => bouton.dataset.message === suivi.exemple) ?? choisi;
    $("message").value = suivi.saisi;
  }
  delete $("lecture").dataset.attente;
  afficher(true);
} catch (erreur) {
  $("lecture").hidden = true;
  $("message").closest(".saisie").hidden = true;
  $("erreur").hidden = false;
  $("erreur").textContent = T.panne(erreur.message);
}
