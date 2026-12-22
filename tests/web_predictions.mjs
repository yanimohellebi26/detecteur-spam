// Appelé par test_web.py : lit {messages, mots} sur l'entrée standard, rend les résultats de la version JavaScript.
import { readFileSync } from "node:fs";

import { analyser, charger, racine } from "../web/detecteur.mjs";

const modele = charger(JSON.parse(readFileSync(new URL("../web/modele.json", import.meta.url), "utf8")));
const { messages, mots } = JSON.parse(readFileSync(0, "utf8"));

const predictions = messages.map((message) => {
  const { verdict, pSpam, score, couverture, mots: details } = analyser(message, modele);
  const somme = details.reduce((total, mot) => total + mot.poids, modele.constante);
  return { verdict, pSpam, couverture, ecartPoids: Math.abs(score - somme) };
});
console.log(JSON.stringify({ predictions, racines: mots.map(racine) }));
