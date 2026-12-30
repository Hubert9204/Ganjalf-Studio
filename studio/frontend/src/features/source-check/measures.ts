// SPDX-License-Identifier: AGPL-3.0-only

// Ganjalf: the quantities a text names, to tell whether a page has the very ones a sentence has: sign, exponent, unit
// and prefix included. -47 °C is not +47 °C, 100 Ω is not 100 kΩ, 1,5 kW is 1500 W. Two ways of writing are the same
// quantity only when they convert exactly; where the text leaves room for two readings the answer is "unclear", never yes.

/** Whether a page has a quantity: `unclear` when it has one that may or may not be the same. */
export type Found = "there" | "unclear" | "absent";
export type Decimal = "," | ".";

interface Unit {
  /** Of the SI base units, "m:1 s:-1". Things that do not convert into each other have a name of their own. */
  kind: string;
  factor: number;
  offset: number;
}
export interface Quantity {
  written: string;
  digits: string;
  /** More than one where "1.500" can be read in two ways; none where it is too large or too small to be held. */
  values: number[];
  sign: "" | "+" | "-" | "±";
  unit: Unit | null;
  /** The unit is that of the next number of a range or a list: "da 10 a 20 °C". */
  shared: boolean;
  /** Something about it cannot be told: "×103" may be a power, "100 k" lacks its unit. */
  doubtful: boolean;
  /** Of a temperature: how much it changes, or how hot it is. "" where the text does not say. */
  heat: "" | "change" | "level";
  from: number;
  to: number;
}

type Dimensions = Record<string, number>;
const si = (dimensions: Dimensions, factor = 1, offset = 0) => ({
  dimensions,
  factor,
  offset,
});

const J = { kg: 1, m: 2, s: -2 };
/** Those that take a prefix. Case counts: mW is not MW, and "5 a settembre" is no current. */
const PREFIXED: Record<string, ReturnType<typeof si>> = {
  m: si({ m: 1 }),
  g: si({ kg: 1 }, 1e-3),
  s: si({ s: 1 }),
  A: si({ A: 1 }),
  K: si({ K: 1 }),
  mol: si({ mol: 1 }),
  cd: si({ cd: 1 }),
  N: si({ kg: 1, m: 1, s: -2 }),
  Pa: si({ kg: 1, m: -1, s: -2 }),
  bar: si({ kg: 1, m: -1, s: -2 }, 1e5),
  J: si(J),
  Wh: si(J, 3600),
  eV: si(J, 1.602176634e-19),
  W: si({ kg: 1, m: 2, s: -3 }),
  V: si({ kg: 1, m: 2, s: -3, A: -1 }),
  Ω: si({ kg: 1, m: 2, s: -3, A: -2 }),
  ohm: si({ kg: 1, m: 2, s: -3, A: -2 }),
  Ohm: si({ kg: 1, m: 2, s: -3, A: -2 }),
  S: si({ kg: -1, m: -2, s: 3, A: 2 }),
  F: si({ kg: -1, m: -2, s: 4, A: 2 }),
  H: si({ kg: 1, m: 2, s: -2, A: -2 }),
  C: si({ A: 1, s: 1 }),
  Ah: si({ A: 1, s: 1 }, 3600),
  T: si({ kg: 1, s: -2, A: -1 }),
  Wb: si({ kg: 1, m: 2, s: -2, A: -1 }),
  l: si({ m: 3 }, 1e-3),
  L: si({ m: 3 }, 1e-3),
  // The same dimensions as others, and not the same thing: watts, joules, turns.
  VA: si({ VA: 1 }),
  var: si({ var: 1 }),
  Nm: si({ torque: 1 }),
  Hz: si({ cycle: 1 }),
  B: si({ byte: 1 }),
  dB: si({ dB: 1 }),
};
const PREFIX: Record<string, number> = {
  p: 1e-12,
  n: 1e-9,
  µ: 1e-6,
  u: 1e-6,
  m: 1e-3,
  c: 1e-2,
  d: 1e-1,
  h: 1e2,
  k: 1e3,
  M: 1e6,
  G: 1e9,
  T: 1e12,
};
const DAY = 86400;
/** No month is a number of days, and yet "1 anno" and "365 giorni" may be the same: how many days a month has, about. */
const MONTH_DAYS = [28, 31];
const ALONE: Record<string, ReturnType<typeof si>> = {
  "%": si({ percent: 1 }),
  "‰": si({ permille: 1 }),
  "°C": si({ K: 1 }, 1, 273.15),
  "°F": si({ K: 1 }, 5 / 9, 459.67),
  "°": si({ degree: 1 }),
  rad: si({ rad: 1 }),
  t: si({ kg: 1 }, 1e3),
  min: si({ s: 1 }, 60),
  h: si({ s: 1 }, 3600),
  day: si({ s: 1 }, DAY),
  week: si({ s: 1 }, 7 * DAY),
  month: si({ month: 1 }),
  year: si({ month: 1 }, 12),
  // Of work, or of so many a week: how many hours there are in it, the text does not say.
  workday: si({ workday: 1 }),
  rpm: si({ turn: 1 }),
  atm: si({ kg: 1, m: -1, s: -2 }, 101325),
  KiB: si({ byte: 1 }, 1024),
  MiB: si({ byte: 1 }, 1024 ** 2),
  GiB: si({ byte: 1 }, 1024 ** 3),
};
/** The units written out, with every prefix that is written out: "150 chilohertz", "3 milliampere", "2 megaohm". */
function writtenOut(): [RegExp, string][] {
  const prefixes: [string, string][] = [
    ["chilo|kilo", "k"],
    ["mega", "M"],
    ["giga", "G"],
    ["tera", "T"],
    ["centi", "c"],
    ["milli", "m"],
    ["micro|mikro", "µ"],
    ["nano", "n"],
    ["pico|piko", "p"],
    ["", ""],
  ];
  const units: [string, string][] = [
    ["watt[\\s-]?(?:ora|ore|hours?|stunden?|heures?)|vatios?[\\s-]hora", "Wh"],
    ["amp(?:e|è|é)res?|amperios?|amps", "A"],
    ["volts?|voltios?", "V"],
    ["watts?|vatios?", "W"],
    ["ohms?|ohmios?", "Ω"],
    ["hertz|hercios?", "Hz"],
    ["farads?|faradios?", "F"],
    ["henr(?:y|ys|ies)|henrios?", "H"],
    ["pascals?|pascales", "Pa"],
    ["newtons?", "N"],
    ["joules?|julios?", "J"],
    ["kelvin", "K"],
    ["tesla", "T"],
    ["metr[oi]|met(?:er|re)s?|metern|m[eè]tres?|metros?", "m"],
    ["gramm[oi]|gramm|grammes?|grams?|gramos?", "g"],
    ["litr[oi]|lit(?:er|re)s?|litern|litros?", "l"],
  ];
  return [
    ...units.flatMap(([unit, symbol]) =>
      prefixes.map(([prefix, short]): [RegExp, string] => [
        new RegExp(`^${prefix ? `(?:${prefix})[\\s-]?` : ""}(?:${unit})(?!\\p{L})`, "iu"),
        short + symbol,
      ]),
    ),
    [/^chil[oi](?!\p{L})/iu, "kg"],
    [/^(?:decibels?|decibelios?|dezibel)(?!\p{L})/iu, "dB"],
    [/^(?:gradi|degrees?|degrés|grados|grad)(?!\p{L})/iu, "°"],
  ];
}
/** Written out: only what cannot be another word. Longer first. */
const WORDS: [RegExp, string][] = [
  [
    /^(?:giri\s*(?:\/\s*min\b\.?|al\s+minuto)|giri\b|r\.?p\.?m\b\.?|rev\/min\b)/iu,
    "rpm",
  ],
  [/^(?:gradi\s+(?:centigradi|celsius)|degrees?\s+celsius|celsius)\b/iu, "°C"],
  [/^(?:per\s?cento|percent|por ciento|pour cent|prozent)\b/iu, "%"],
  ...writtenOut(),
  [/^(?:second[oi]|seconds?|secondes?|segundos?|sekunden?)(?!\p{L})/iu, "s"],
  [/^(?:minut[oi]s?|minutes?|minuten?)(?!\p{L})/iu, "min"],
  [/^(?:or[ae]|hours?|stunden?|heures?|horas?)(?!\p{L})/iu, "h"],
  [
    /^(?:giorn[oi]\s+(?:lavorativ|feriali?)\p{L}*|(?:working|business)\s+days?|arbeitstagen?|arbeitstage?|jours?\s+ouvr\p{L}*|d[ií]as?\s+(?:hábil|laborable)\p{L}*)/iu,
    "workday",
  ],
  [/^(?:giorn[oi]|days?|tag(?:en?)?|jours?|d[ií]as?)(?!\p{L})/iu, "day"],
  [/^(?:settiman[ae]|weeks?|wochen?|semaines?|semanas?)(?!\p{L})/iu, "week"],
  [/^(?:mes[ei]|months?|monat(?:en?)?|mois|meses)(?!\p{L})/iu, "month"],
  [/^(?:ann[oi]|years?|jahr(?:en?)?|années?|ans?|años?)(?!\p{L})/iu, "year"],
];

const SMALL_DIGITS: Record<string, string> = {
  "⁰": "0",
  "¹": "1",
  "²": "2",
  "³": "3",
  "⁴": "4",
  "⁵": "5",
  "⁶": "6",
  "⁷": "7",
  "⁸": "8",
  "⁹": "9",
  "⁻": "-",
  "⁺": "+",
};
const small = (text: string) =>
  [...text].map((c) => SMALL_DIGITS[c] ?? c).join("");
const DASHES = "\\-\u2010\u2011\u2012\u2013\u2212\uFE63\uFF0D";

function one(symbol: string): ReturnType<typeof si> | undefined {
  if (Object.hasOwn(ALONE, symbol)) return ALONE[symbol];
  if (Object.hasOwn(PREFIXED, symbol)) return PREFIXED[symbol];
  const [first, rest] = [symbol[0], symbol.slice(1)];
  if (!(Object.hasOwn(PREFIX, first) && Object.hasOwn(PREFIXED, rest)))
    return undefined;
  const base = PREFIXED[rest];
  return si(base.dimensions, base.factor * PREFIX[first]);
}

const SYMBOL = new RegExp(
  `^(°\\s?[CF](?![\\p{L}])|[%‰°]|[\\p{L}]+)(\\^?[${DASHES}]?\\d(?!\\d)|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?`,
  "u",
);

export const measured = (rest: string) =>
  unitAt(rest.replace(/^\s/, "").slice(0, 40)) !== null;

/** The unit at the start of a text, and how much of the text it takes. */
function unitAt(text: string): { unit: Unit; length: number } | null {
  for (const [word, symbol] of WORDS) {
    const match = word.exec(text);
    const known = match && one(symbol);
    if (match && known)
      return {
        unit: made(known.dimensions, known.factor, known.offset),
        length: match[0].length,
      };
  }
  // N·m is a torque however it is written, and not the joule it would come to.
  const torque = /^(k|M|m)?N\s?[·⋅.*]?\s?(m?)m(?![\p{L}\d²³⁴^])/u.exec(text);
  if (torque) {
    const factor = (torque[1] ? PREFIX[torque[1]] : 1) * (torque[2] ? 1e-3 : 1);
    return { unit: made({ torque: 1 }, factor, 0), length: torque[0].length };
  }
  const total: Dimensions = {};
  let factor = 1;
  let offset = 0;
  let at = 0;
  let terms = 0;
  let below = false;
  let open = false;
  for (;;) {
    const match = SYMBOL.exec(text.slice(at));
    const known =
      match && one(match[1].replace(/\s/g, "").replace("\u03BC", "µ"));
    if (!(match && known)) break;
    const power =
      Number(
        small(match[2] ?? "1")
          .replace("^", "")
          .replace(new RegExp(`[${DASHES}]`), "-"),
      ) * (below ? -1 : 1);
    if (!Number.isFinite(power)) return null;
    for (const [name, times] of Object.entries(known.dimensions))
      total[name] = (total[name] ?? 0) + times * power;
    factor *= known.factor ** power;
    offset = known.offset;
    at += match[0].length;
    terms += 1;
    const next = /^\s?([/·⋅*])\s?(\()?/u.exec(text.slice(at));
    if (open && text[at] === ")") {
      at += 1;
      open = false;
      if (!/^\s?[/·⋅*]/u.test(text.slice(at))) break;
      continue;
    }
    if (!next || !SYMBOL.test(text.slice(at + next[0].length))) break;
    const symbol = SYMBOL.exec(text.slice(at + next[0].length))?.[1] ?? "";
    if (!one(symbol.replace(/\s/g, "").replace("\u03BC", "µ"))) {
      // "5 V/cella": of a volt we know, of the cell nothing.
      return {
        unit: {
          kind: `?${text.slice(0, at + next[0].length)}${symbol}`,
          factor: 1,
          offset: 0,
        },
        length: at + next[0].length + symbol.length,
      };
    }
    at += next[0].length;
    if (next[1] === "/") below = true;
    else if (!open) below = false;
    if (next[2]) open = true;
  }
  if (terms === 0) return null;
  return { unit: made(total, factor, terms === 1 ? offset : 0), length: at };
}

function made(dimensions: Dimensions, factor: number, offset: number): Unit {
  const kind = Object.entries(dimensions)
    .filter(([, times]) => times !== 0)
    .sort(([a], [b]) => (a < b ? -1 : 1))
    .map(([name, times]) => `${name}:${times}`)
    .join(" ");
  return { kind, factor, offset };
}

/** Which mark a text writes its decimals with, where it lets one tell. */
export function decimalOf(text: string): Decimal | undefined {
  const comma =
    /(?<![\d.,])\d+,(?:\d{1,2}|\d{4,})(?![\d.,]?\d)|\d\.\d{3},\d|\d\.\d{3}\.\d{3}/.test(
      text,
    );
  const dot =
    /(?<![\d.,])\d+\.(?:\d{1,2}|\d{4,})(?![\d.,]?\d)|\d,\d{3}\.\d|\d,\d{3},\d{3}/.test(
      text,
    );
  return comma === dot ? undefined : comma ? "," : ".";
}

function valuesOf(written: string, decimal: Decimal | undefined): number[] {
  const digits = written.replace(/['\u00a0\u202f ]/g, "");
  const both = /^\d{1,3}(?:([.,])\d{3})+([.,])\d+$/.exec(digits);
  if (both && both[1] !== both[2]) {
    const cut = digits.lastIndexOf(both[2]);
    return [
      Number(
        `${digits.slice(0, cut).replace(/[.,]/g, "")}.${digits.slice(cut + 1)}`,
      ),
    ];
  }
  const marks = digits.match(/[.,]/g) ?? [];
  if (marks.length === 0) return [Number(digits)];
  const whole = Number(digits.replace(/[.,]/g, ""));
  if (marks.length > 1)
    return /^\d{1,3}(?:[.,]\d{3})+$/.test(digits) ? [whole] : [];
  const parted = Number(digits.replace(",", "."));
  // "1.500" is one and a half here and fifteen hundred there; "0.500" is no way to write five hundred.
  if (!/^[1-9]\d{0,2}[.,]\d{3}$/.test(digits)) return [parted];
  if (decimal) return [marks[0] === decimal ? parted : whole];
  return [parted, whole];
}

const DIGITS =
  "\\d{1,3}(?:[.,'\u00a0\u202f ]\\d{3})+(?!\\d)(?:[.,]\\d+)?|\\d+(?:[.,]\\d+)?";
const POWER = `\\s?[×x·⋅*]\\s?10(?:\\s?(?:\\^|\\*\\*)\\s?\\(?([+${DASHES}]?\\d{1,9})\\)?|([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|([${DASHES}]\\d{1,2})(?!\\d))|[eE]([+${DASHES}]?\\d{1,9})(?![\\p{L}\\d])`;
const QUANTITY = new RegExp(
  `(?<![\\p{L}\\d_]|\\d[.,])(${DIGITS})(?:${POWER})?(?:([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\\^([+${DASHES}]?\\d{1,9}))?`,
  "gu",
);
const SIGN = new RegExp(
  `(?:(±|\\+\\s?/\\s?[${DASHES}])\\s?|(?<![\\p{L}\\p{N})%°])(\\+|[${DASHES}])|(\u2212)\\s?|(?<![\\p{L}])(meno|minus|menos|moins|минус|мінус)\\s)$`,
  "iu",
);
/** A sign written apart from its number, "è - 47 °C": what stands before tells it from the dash of a list or an aside. */
const APART = new RegExp(`([+${DASHES}])[ \\t\u00a0\u202f]+$`, "u");
const SIGNED_AFTER =
  /(?:[=:≈~≤≥<>(]|(?<![\p{L}\p{N}])(?:è|sono|vale|di|ad?|da|tra|fra|is|are|of|at|to|from|between|ist|bei|von|bis|es|son|de|est|à))[ \t\u00a0\u202f]*$/iu;
const JOINED = new RegExp(`^\\s*[+${DASHES}]\\s*$`, "u");

function signApart(
  text: string,
  at: number,
  last: Quantity | undefined,
): { sign: "" | "+" | "-"; doubtful: boolean } | null {
  const mark = APART.exec(text.slice(Math.max(0, at - 8), at));
  if (!mark) return null;
  // "10 - 20 °C" is a range, "5 V + 3 V" a sum.
  if (last && JOINED.test(text.slice(last.to, at)))
    return { sign: "", doubtful: false };
  const told = SIGNED_AFTER.test(
    text.slice(Math.max(0, at - 24), at - mark[0].length),
  );
  if (mark[1] === "+") return { sign: told ? "+" : "", doubtful: false };
  return told || mark[1] === "\u2212"
    ? { sign: "-", doubtful: false }
    : { sign: "", doubtful: true };
}

const CHANGES =
  /differen|salto termic|sbalz|variazion|escursion|scart[oi]|toller|toleran|increment|aument|riduzion|riduc|diminu|innalz|abbass|sovratemperatur|(?<!\p{L})(?:sal(?:e|ire|ita|gono)|scend\p{L}*|cal(?:a|o|are|ano)|cresc\p{L}*|ris(?:e|es|ing)|rose|increas\p{L}*|decreas\p{L}*|drop\p{L}*|falls?|chang\p{L}*|delta|spread|swing|anstieg|steig\p{L}*|sink\p{L}*|unterschied|hausse|baisse|écart|diferencia|sube|baja)(?!\p{L})|[ΔΔ∆]\s?[TtθϑΘ]/iu;
const REACHES = new RegExp(
  `(?<!\\p{L})(?:ad?|al|da|dal|dai|to|from|at|until|tra|fra|between|auf|bis|von|à|hasta|desde)(?:\\s(?:circa|about))?\\s*[+${DASHES}]?\\s*$`,
  "iu",
);
const LEVELS =
  /temp[eé]ratur|ambient|umgebung|boll[eio]|boil|fond[eo]|fusion|melt|freez|congel|siede|schmelz/iu;
const MORE =
  /^\s*(?:in\s(?:più|meno)|(?:di\s)?(?:differenza|scarto|salto)|(?:sopra|sotto|oltre|above|below|over|higher|lower|warmer|cooler|colder|hotter)(?!\s(?:lo\s)?zero))(?!\p{L})/iu;

/** 5 °C more are 5 K more, and the 5 °C of a room are 278.15 K: which of the two, by the words around it. */
function heatOf(text: string, from: number, to: number): Quantity["heat"] {
  if (MORE.test(text.slice(to, to + 24))) return "change";
  const before = text
    .slice(Math.max(0, from - 90), from)
    .split(/[.;!?|](?=\s)|\n/u)
    .at(-1) as string;
  const reaches = REACHES.test(before);
  if (CHANGES.test(before)) return reaches ? "level" : "change";
  return reaches || LEVELS.test(before) ? "level" : "";
}

const LEAST = 2 ** -1022;
/** Not held by a number: 1e999 is not infinite, and is not 2e999 either. */
const held = (of: number) =>
  of === 0 || (Number.isFinite(of) && Math.abs(of) >= LEAST);

const NAMED = new RegExp(`\\p{L}[+${DASHES}]{1,2}$`, "u");
const JOINS = new RegExp(
  `^\\s?(?:[${DASHES}/,;]|a|e|ed|o|to|and|or|y|et|und|bis)\\s?$|^\\s(?:a|e|ed|o|to|and|or|y|et|und|bis)\\s(?:[+${DASHES}])?$`,
  "iu",
);

const HEAT = "K:1";

/** Every quantity a text names. Digits that are part of a name (R1, QA77) are none. */
export function quantitiesIn(
  text: string,
  decimal = decimalOf(text),
): Quantity[] {
  const found: Quantity[] = [];
  for (const match of text.matchAll(QUANTITY)) {
    const [whole, digits, caret, raised, flat, short, raisedAlone, caretAlone] =
      match;
    const at = match.index;
    // The exponent of the unit before: "m·s^-2".
    if (at < (found.at(-1)?.to ?? 0)) continue;
    const plain = valuesOf(digits, decimal);
    if (plain.length === 0) continue;
    let values = plain;
    const alone = raisedAlone ?? caretAlone;
    const written = caret ?? raised ?? flat ?? short;
    if (written !== undefined) {
      const power = Number(
        small(written).replace(new RegExp(`[${DASHES}]`), "-"),
      );
      values = values.map((value) => value * 10 ** power);
    } else if (alone)
      values = values.map(
        (value) =>
          value ** Number(small(alone).replace(new RegExp(`[${DASHES}]`), "-")),
      );
    if (values.some((of, n) => !held(of) || (of === 0 && plain[n] !== 0)))
      values = [];
    const before = text.slice(Math.max(0, at - 8), at);
    const apart = signApart(text, at, found.at(-1));
    const sign = apart ? null : SIGN.exec(before);
    const rest = text.slice(at + whole.length);
    const gap = /^[\s\u00a0\u202f]?/u.exec(rest)?.[0].length ?? 0;
    const unit = unitAt(rest.slice(gap, gap + 40));
    const end = at + whole.length + (unit ? gap + unit.length : 0);
    // C++17, UTF-8, IRF-540.
    if (!unit && NAMED.test(before)) continue;
    const bare = !unit && /^\s?[kKMGµμ](?![\p{L}\p{N}])/u.test(rest);
    found.push({
      written:
        `${apart?.sign ?? ""}${sign ? sign[0].trim() : ""}${sign?.[4] ? " " : ""}${text.slice(at, end)}`.trim(),
      digits: whole,
      values,
      sign:
        apart?.sign ??
        (!sign ? "" : sign[1] ? "±" : sign[2] === "+" ? "+" : "-"),
      unit: unit?.unit ?? null,
      shared: false,
      doubtful:
        bare ||
        Boolean(apart?.doubtful) ||
        /[×·⋅]\s?$/u.test(before) ||
        /^\s?[×·⋅]\s?10\d/u.test(rest),
      heat: "",
      from: at,
      to: end,
    });
  }
  for (let n = found.length - 2; n >= 0; n--) {
    const next = found[n + 1];
    if (
      found[n].unit ||
      !next.unit ||
      !JOINS.test(text.slice(found[n].to, next.from))
    )
      continue;
    found[n].unit = next.unit;
    found[n].shared = true;
  }
  for (const one of found) {
    if (one.unit?.kind !== HEAT) continue;
    one.heat = one.sign === "±" ? "change" : heatOf(text, one.from, one.to);
  }
  return found;
}

export const LARGEST_IN_LETTERS = 12;
/** Zero to twelve in letters. In another language the answer is "unsure", not a wrong yes. */
export const IN_LETTERS = [
  "zero|null|cero|zéro",
  "un|uno|una|one|ein|eine|einen|une",
  "due|two|zwei|dos|deux",
  "tre|three|drei|tres|trois",
  "quattro|four|vier|cuatro|quatre",
  "cinque|five|fünf|cinco|cinq",
  "sei|six|sechs|seis",
  "sette|seven|sieben|siete|sept",
  "otto|eight|acht|ocho|huit",
  "nove|nine|neun|nueve|neuf",
  "dieci|ten|zehn|diez|dix",
  "undici|eleven|elf|once|onze",
  "dodici|twelve|zwölf|doce|douze",
].map((words) => new RegExp(`(?<![\\p{L}])(?:${words})(?![\\p{L}])`, "iu"));

/** The quantities of a page, those it writes in letters too: "due anni". In an answer "un giorno" may be no quantity. */
export function quantitiesOn(
  page: string,
  decimal = decimalOf(page),
): Quantity[] {
  const found = quantitiesIn(page, decimal);
  for (const [value, words] of IN_LETTERS.entries()) {
    for (const match of page.matchAll(new RegExp(words, "giu"))) {
      const at = match.index;
      const end = at + match[0].length;
      const gap = /^\s/u.test(page.slice(end)) ? 1 : 0;
      const unit = gap ? unitAt(page.slice(end + gap, end + gap + 40)) : null;
      // "Una T", "un m": a letter alone after a word is a name sooner than a unit.
      if (!unit || unit.length < 2) continue;
      const to = end + gap + unit.length;
      const quantity: Quantity = {
        written: page.slice(at, to),
        digits: match[0],
        values: [value],
        sign: "",
        unit: unit.unit,
        shared: false,
        doubtful: false,
        heat: "",
        from: at,
        to,
      };
      if (unit.unit.kind === HEAT) quantity.heat = heatOf(page, at, to);
      found.push(quantity);
    }
  }
  return found.sort((a, b) => a.from - b.from);
}

const close = (a: number, b: number) =>
  held(a) &&
  held(b) &&
  (a === b || Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b)));

const asChange = (one: Quantity): Quantity => ({
  ...one,
  unit: one.unit && { ...one.unit, offset: 0 },
});
const less = (came: Found, sure = false): Found =>
  came === "there" && !sure ? "unclear" : came;

const [TIME, MONTHS, WORKDAYS] = ["s:1", "month:1", "workday:1"];

/** Lengths of time that do not convert exactly and may still be the same one: that is for the reader to tell. */
function mayLast(one: Quantity, two: Quantity): boolean {
  const [days, others] = one.unit?.kind === TIME ? [one, two] : [two, one];
  if (!days.unit || days.unit.kind !== TIME || !others.unit) return false;
  const inUnits = (each: Quantity) =>
    each.values.map((value) => value * (each.unit?.factor ?? 1));
  if (![MONTHS, WORKDAYS].includes(others.unit.kind)) return false;
  const span = others.unit.kind === MONTHS ? MONTH_DAYS : [1, 7 / 5];
  return inUnits(days).some((time) =>
    inUnits(others).some(
      (many) =>
        time / DAY >= many * span[0] && time / DAY <= many * span[1] + 2,
    ),
  );
}

function same(said: Quantity, page: Quantity): Found {
  const [mine, theirs] = [said.unit, page.unit];
  let sure = !(said.doubtful || page.doubtful);
  if (mine && theirs && mine.kind !== theirs.kind) {
    if (mayLast(said, page)) return "unclear";
    // The unit lent by the next number may not be its own.
    return (said.shared || page.shared) && equal(said, page, false) !== "absent"
      ? "unclear"
      : "absent";
  }
  if (said.values.length === 0 || page.values.length === 0) return "unclear";
  const units = Boolean(mine && theirs);
  if (mine?.kind === HEAT && theirs?.kind === HEAT) {
    const agree = said.heat === page.heat;
    if (mine.offset === theirs.offset) {
      if (!agree && said.heat && page.heat) sure = false;
    } else if (!(agree && said.heat)) {
      // 5 °C and 5 K are the same rise, 5 °C and 278.15 K the same air: nothing says which is meant.
      const rise = equal(asChange(said), asChange(page), true);
      return rise === "absent" ? less(equal(said, page, true)) : "unclear";
    } else if (said.heat === "change")
      return less(equal(asChange(said), asChange(page), true), sure);
  }
  if (
    Boolean(mine) !== Boolean(theirs) &&
    !(said.shared && !theirs) &&
    !(page.shared && !mine)
  )
    sure = false;
  const came = equal(said, page, units);
  return less(came, sure);
}

function equal(said: Quantity, page: Quantity, units: boolean): Found {
  const value = (one: Quantity, of: number, turned: boolean) => {
    const signed = (one.sign === "-") === turned ? of : -of;
    return units && one.unit
      ? (signed + one.unit.offset) * one.unit.factor
      : signed;
  };
  /** Whether the conversion can be held: 1e308 km cannot, in metres. */
  const kept = (one: Quantity, of: number) => {
    const came = value(one, of, false);
    return (
      held(came) && (came !== 0 || of === 0 || Boolean(one.unit?.offset))
    );
  };
  const twice = said.values.length + page.values.length > 2;
  const alike =
    said.written.replace(/\s/g, "") === page.written.replace(/\s/g, "");
  for (const a of said.values) {
    for (const b of page.values) {
      if (!(kept(said, a) && kept(page, b))) return "unclear";
      if (said.sign === "±" || page.sign === "±") {
        if (
          !close(
            value({ ...said, sign: "" }, a, false),
            value({ ...page, sign: "" }, b, false),
          )
        )
          continue;
        return said.sign === page.sign && (!twice || alike)
          ? "there"
          : "unclear";
      }
      if (close(value(said, a, false), value(page, b, false)))
        return twice && !alike ? "unclear" : "there";
      // "47 below zero": the sign may be in the words of one of the two.
      const unsaid = said.sign === "" || page.sign === "";
      if (
        unsaid &&
        a !== 0 &&
        close(value(said, a, true), value(page, b, false))
      )
        return "unclear";
    }
  }
  return "absent";
}

export function findIn(said: Quantity, page: readonly Quantity[]): Found {
  let best: Found = "absent";
  for (const one of page) {
    const came = same(said, one);
    if (came === "there") return came;
    if (came === "unclear") best = came;
  }
  return best;
}

/** Whether a page has the digits at all, whatever their sign and unit. */
export const hasDigits = (said: Quantity, page: readonly Quantity[]) =>
  page.some((one) =>
    one.values.some((value) => said.values.some((mine) => close(value, mine))),
  );

/** Whether a text speaks of the same kind of quantity, and not with this one. */
export function otherThan(said: Quantity, quote: readonly Quantity[]): boolean {
  const alike = quote.filter(
    (one) => said.unit && one.unit?.kind === said.unit.kind,
  );
  return alike.length > 0 && findIn(said, alike) !== "there";
}
