// Les deux modèles du projet, réécrits pour le navigateur : aucun message n'est envoyé à un serveur.
// tests/test_web.py vérifie que P(spam), le verdict et les racines sont ceux de la version Python.

const VOYELLES = "aeiouy";
const DOUBLES = ["bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"];
const AVANT_LI = "cdeghkmnrt";
const SUFFIXES_1A = ["sses", "ied", "ies", "us", "ss", "s"];
const SUFFIXES_1B = ["eedly", "ingly", "edly", "eed", "ing", "ed"];
const SUFFIXES_2 = [
  "ization", "ational", "fulness", "ousness", "iveness", "tional", "biliti", "lessli", "entli", "ation", "alism",
  "aliti", "ousli", "iviti", "fulli", "enci", "anci", "abli", "izer", "ator", "alli", "bli", "ogi", "li",
];
const SUFFIXES_3 = ["ational", "tional", "alize", "icate", "iciti", "ative", "ical", "ness", "ful"];
const SUFFIXES_4 = [
  "ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate", "iti", "ous", "ive", "ize", "ion",
  "al", "er", "ic",
];
const EXCEPTIONS = new Map(Object.entries({
  skis: "ski", skies: "sky", dying: "die", lying: "lie", tying: "tie", idly: "idl", gently: "gentl", ugly: "ugli",
  early: "earli", only: "onli", singly: "singl", sky: "sky", news: "news", howe: "howe", atlas: "atlas",
  cosmos: "cosmos", bias: "bias", andes: "andes", inning: "inning", innings: "inning", outing: "outing",
  outings: "outing", canning: "canning", cannings: "canning", herring: "herring", herrings: "herring",
  earring: "earring", earrings: "earring", proceed: "proceed", proceeds: "proceed", proceeded: "proceed",
  proceeding: "proceed", exceed: "exceed", exceeds: "exceed", exceeded: "exceed", exceeding: "exceed",
  succeed: "succeed", succeeds: "succeed", succeeded: "succeed", succeeding: "succeed",
}));

const voyelle = (c) => c !== undefined && VOYELLES.includes(c);

/** Partie du mot qui suit la première consonne placée après une voyelle. */
function region(mot) {
  for (let i = 1; i < mot.length; i++) {
    if (!voyelle(mot[i]) && voyelle(mot[i - 1])) return mot.slice(i + 1);
  }
  return "";
}

/** Racine Snowball anglaise, portée de nltk.stem.snowball.EnglishStemmer (mots en a-z). */
export function racine(entree) {
  let mot = entree.toLowerCase();
  if (mot.length <= 2) return mot;
  if (EXCEPTIONS.has(mot)) return EXCEPTIONS.get(mot);

  // Un y en tête ou après une voyelle compte comme une consonne : il est noté Y
  const lettres = [...mot];
  if (lettres[0] === "y") lettres[0] = "Y";
  for (let i = 1; i < lettres.length; i++) {
    if (voyelle(lettres[i - 1]) && lettres[i] === "y") lettres[i] = "Y";
  }
  mot = lettres.join("");

  let r1;
  if (mot.startsWith("gener") || mot.startsWith("arsen")) r1 = mot.slice(5);
  else if (mot.startsWith("commun")) r1 = mot.slice(6);
  else r1 = region(mot);
  let r2 = region(r1);

  const couper = (n) => {
    mot = mot.slice(0, -n);
    r1 = r1.slice(0, -n);
    r2 = r2.slice(0, -n);
  };
  const remplacer = (suffixe, nouveau, r2Court = "") => {
    const n = suffixe.length;
    mot = mot.slice(0, -n) + nouveau;
    r1 = r1.length >= n ? r1.slice(0, -n) + nouveau : "";
    r2 = r2.length >= n ? r2.slice(0, -n) + nouveau : r2Court;
  };
  const derniere = (lettre) => {
    mot = mot.slice(0, -1) + lettre;
    if (r1) r1 = r1.slice(0, -1) + lettre;
    if (r2) r2 = r2.slice(0, -1) + lettre;
  };
  const trouver = (suffixes) => suffixes.find((s) => mot.endsWith(s));

  // Étape 1a
  let s = trouver(SUFFIXES_1A);
  if (s === "sses") couper(2);
  else if (s === "ied" || s === "ies") couper(mot.length - 3 > 1 ? 2 : 1);
  else if (s === "s" && [...mot.slice(0, -2)].some(voyelle)) couper(1);

  // Étape 1b
  s = trouver(SUFFIXES_1B);
  if (s === "eed" || s === "eedly") {
    if (r1.endsWith(s)) remplacer(s, "ee");
  } else if (s && [...mot.slice(0, -s.length)].some(voyelle)) {
    couper(s.length);
    const n = mot.length;
    if (["at", "bl", "iz"].some((f) => mot.endsWith(f))) {
      mot += "e";
      r1 += "e";
      if (mot.length > 5 || r1.length >= 3) r2 += "e";
    } else if (DOUBLES.some((d) => mot.endsWith(d))) {
      couper(1);
    } else if (r1 === "" && (
      (n >= 3 && !voyelle(mot[n - 1]) && !"wxY".includes(mot[n - 1]) && voyelle(mot[n - 2]) && !voyelle(mot[n - 3]))
      || (n === 2 && voyelle(mot[0]) && !voyelle(mot[1]))
    )) {
      mot += "e";
      if (r2) r2 += "e";
    }
  }

  // Étape 1c
  if (mot.length > 2 && "yY".includes(mot.at(-1)) && !voyelle(mot.at(-2))) derniere("i");

  // Étape 2
  s = trouver(SUFFIXES_2);
  if (s && r1.endsWith(s)) {
    if (["tional", "entli", "fulli", "lessli"].includes(s)) couper(2);
    else if (["enci", "anci", "abli"].includes(s)) derniere("e");
    else if (s === "izer" || s === "ization") remplacer(s, "ize");
    else if (["ational", "ation", "ator"].includes(s)) remplacer(s, "ate", "e");
    else if (["alism", "aliti", "alli"].includes(s)) remplacer(s, "al");
    else if (s === "fulness") couper(4);
    else if (s === "ousli" || s === "ousness") remplacer(s, "ous");
    else if (s === "iveness" || s === "iviti") remplacer(s, "ive", "e");
    else if (s === "biliti" || s === "bli") remplacer(s, "ble");
    else if (s === "ogi") { if (mot.at(-4) === "l") couper(1); }
    else if (s === "li" && mot.length > 2 && AVANT_LI.includes(mot.at(-3))) couper(2);
  }

  // Étape 3
  s = trouver(SUFFIXES_3);
  if (s && r1.endsWith(s)) {
    if (s === "tional") couper(2);
    else if (s === "ational") remplacer(s, "ate");
    else if (s === "alize") couper(3);
    else if (["icate", "iciti", "ical"].includes(s)) remplacer(s, "ic");
    else if (s === "ful" || s === "ness") couper(s.length);
    else if (s === "ative" && r2.endsWith(s)) couper(5);
  }

  // Étape 4
  s = trouver(SUFFIXES_4);
  if (s && r2.endsWith(s)) {
    if (s !== "ion") couper(s.length);
    else if (mot.length > 3 && "st".includes(mot.at(-4))) couper(3);
  }

  // Étape 5
  if (r2.endsWith("l") && mot.at(-2) === "l") mot = mot.slice(0, -1);
  else if (r2.endsWith("e")) mot = mot.slice(0, -1);
  else if (r1.endsWith("e") && mot.length >= 4 && (
    voyelle(mot.at(-2)) || "wxY".includes(mot.at(-2)) || !voyelle(mot.at(-3)) || voyelle(mot.at(-4))
  )) mot = mot.slice(0, -1);

  return mot.replaceAll("Y", "y");
}

// Même expression que pretraitement.LIEN
const LIEN = new RegExp(
  "(?:https?://|www\\.)[^ \\t\\r\\n]+"
  + "|\\b[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.(?:com|net|org|co|uk|fr|ly|info|biz|io|mobi)\\b(?:/[^ \\t\\r\\n]*)?",
  "g",
);

// Mêmes expressions que modele_recent.BALISES et EFFACES (les mots de temps viennent du modèle exporté)
const BALISES = /<[A-Za-z_]+>|\[_[A-Za-z_]+_\]/g;
const EFFACES = [
  /[a-z0-9._%+-]+@[a-z0-9.-]+/g,
  /(?:https?:|www\.)[^ \t\r\n]*/g,
  /\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|co|uk|fr|ly|info|biz|io|mobi)\b(?:\/[^ \t\r\n]*)?/g,
  /\[(?:link|url|lien)\]/g,
  /[a-z0-9]*[0-9][a-z0-9]*/g,
  /\baujourd[^\n]?hui\b/g,
];
const enEspaces = (s) => " ".repeat(s.length);

/** Prépare un modèle exporté par exporter_web.py (2011) ou modele_recent.py (récent). */
export function charger(json) {
  return {
    ...json,
    traits: new Map(Object.entries(json.traits)),
    motsVides: new Set(json.mots_vides),
    effaces: json.preparation === "recent"
      ? [...EFFACES, new RegExp(`\\b(?:${json.mots_effaces.join("|")})\\b`, "g")] : null,
  };
}

/** Minuscules sans accents, longueur inchangée : les positions restent celles du message. */
function plier(texte) {
  let resultat = "";
  for (const c of texte) {
    const nu = c.normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
    resultat += nu.length === c.length ? nu : c;
  }
  return resultat;
}

/** Mots du message pour le modèle récent : ce que les balises des corpus peuvent cacher est effacé. */
function motsRecents(texte, modele) {
  const plie = plier(texte.replace(BALISES, enEspaces));
  const prepare = modele.effaces.reduce((s, motif) => s.replace(motif, enEspaces), plie);
  return [...prepare.matchAll(/[a-z]{2,}/g)].map((m) => ({
    debut: m.index, fin: m.index + m[0].length, racine: m[0], vide: false, dansLien: false,
    connu: modele.traits.has(m[0]), poids: 0,
  }));
}

function mots2011(texte, modele) {
  const minuscules = texte.toLowerCase();
  const liens = [...minuscules.matchAll(LIEN)].map((m) => [m.index, m.index + m[0].length]);
  return [...minuscules.matchAll(/[a-z]+/g)].map((m) => {
    const vide = modele.motsVides.has(m[0]);
    const base = vide ? m[0] : racine(m[0]);
    return {
      debut: m.index,
      fin: m.index + m[0].length,
      racine: base,
      vide,
      dansLien: liens.some(([a, b]) => m.index >= a && m.index < b),
      connu: vide || modele.traits.has(base),
      poids: 0,
    };
  });
}

/** En dessous, un seul mot fréquent dans les arnaques (« Votre ») suffit à faire basculer la réponse. */
export const MOTS_MIN = 5;

/** Le message a des mots, mais trop peu pour être jugé. Les liens ne comptent pas. */
export function tropCourt(texte) {
  const sansLien = texte.toLowerCase().replace(LIEN, " ");
  const nombre = (sansLien.match(/\p{L}[\p{L}\p{M}]+/gu) ?? []).length;
  return nombre > 0 && nombre < MOTS_MIN;
}

/**
 * Analyse un message. `texte`, dans le résultat, est celui auquel se rapportent les positions des mots.
 * `mots` donne, pour chaque mot du texte, sa position et son poids : la somme des poids et de la
 * constante du modèle est le score dont on tire P(spam). Le poids d'une paire de mots est partagé en deux.
 */
export function analyser(texte, modele) {
  if (modele.effaces) texte = texte.normalize("NFC");
  const mots = modele.effaces ? motsRecents(texte, modele) : mots2011(texte, modele);

  // TF-IDF : mots d'au moins deux lettres et paires de mots voisins, normalisés (L2)
  const jetons = mots.filter((m) => !m.vide && m.racine.length > 1 && !modele.motsVides.has(m.racine));
  const occurrences = new Map();
  const ajouter = (trait, porteurs) => {
    if (!modele.traits.has(trait)) return;
    if (!occurrences.has(trait)) occurrences.set(trait, []);
    occurrences.get(trait).push(porteurs);
  };
  jetons.forEach((jeton, i) => {
    ajouter(jeton.racine, [jeton]);
    if (i + 1 < jetons.length) ajouter(`${jeton.racine} ${jetons[i + 1].racine}`, [jeton, jetons[i + 1]]);
  });
  let carres = 0;
  for (const [trait, liste] of occurrences) carres += (liste.length * modele.traits.get(trait)[0]) ** 2;
  const norme = Math.sqrt(carres) || 1;

  let score = modele.constante;
  for (const [trait, liste] of occurrences) {
    const [idf, coefficient] = modele.traits.get(trait);
    const parOccurrence = (idf * coefficient) / norme;
    score += parOccurrence * liste.length;
    for (const porteurs of liste) for (const mot of porteurs) mot.poids += parOccurrence / porteurs.length;
  }
  const pSpam = 1 / (1 + Math.exp(-score));

  const lisibles = mots.filter((m) => !m.dansLien && m.fin - m.debut > 1);
  const couverture = lisibles.length ? lisibles.filter((m) => m.connu).length / lisibles.length : null;
  let verdict = "ham";
  if (couverture === null) verdict = "indéterminé";
  else if (pSpam >= modele.seuil) verdict = "spam";
  else if (couverture < modele.couverture_min) verdict = "indéterminé";

  return { verdict, pSpam, score, couverture, mots, texte };
}
