// Appelé par test_web.py et test_modele_recent.py : lit {messages, mots} sur l'entrée standard et rend les
// résultats de la version JavaScript. Argument facultatif : le fichier de modèle, dans web/.
import { readFileSync } from "node:fs";

import { analyser, charger, racine, tropCourt } from "../web/detecteur.mjs";

const fichier = process.argv[2] ?? "modele.json";
const modele = charger(JSON.parse(readFileSync(new URL(`../web/${fichier}`, import.meta.url), "utf8")));
const { messages, mots } = JSON.parse(readFileSync(0, "utf8"));

const predictions = messages.map((message) => {
  const { verdict, pSpam, score, couverture, mots: details } = analyser(message, modele);
  const somme = details.reduce((total, mot) => total + mot.poids, modele.constante);
  return { verdict, pSpam, couverture, ecartPoids: Math.abs(score - somme) };
});
console.log(JSON.stringify({ predictions, racines: mots.map(racine), courts: messages.map(tropCourt) }));
