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
  /** More than one where "1.500" can be read in two ways. */
  values: number[];
  sign: "" | "+" | "-" | "±";
  unit: Unit | null;
  /** The unit is that of the next number of a range or a list: "da 10 a 20 °C". */
  shared: boolean;
  /** Something about it cannot be told: "×103" may be a power, "100 k" lacks its unit. */
  doubtful: boolean;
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
  rpm: si({ turn: 1 }),
  atm: si({ kg: 1, m: -1, s: -2 }, 101325),
  KiB: si({ byte: 1 }, 1024),
  MiB: si({ byte: 1 }, 1024 ** 2),
  GiB: si({ byte: 1 }, 1024 ** 3),
};
/** Written out: only what cannot be another word. Longer first. */
const WORDS: [RegExp, string][] = [
  [
    /^(?:giri\s*(?:\/\s*min\b\.?|al\s+minuto)|giri\b|r\.?p\.?m\b\.?|rev\/min\b)/iu,
    "rpm",
  ],
  [/^(?:gradi\s+(?:centigradi|celsius)|degrees?\s+celsius|celsius)\b/iu, "°C"],
  [/^(?:per\s?cento|percent|por ciento|pour cent|prozent)\b/iu, "%"],
  [/^milli[\s-]?amp(?:e|è)res?\b/iu, "mA"],
  [/^amp(?:e|è)res?\b/iu, "A"],
  [/^kilo[\s-]?volts?\b/iu, "kV"],
  [/^milli[\s-]?volts?\b/iu, "mV"],
  [/^volts?\b/iu, "V"],
  [/^(?:kilo|chilo)[\s-]?watt[\s-]?(?:ora|ore|hours?)\b/iu, "kWh"],
  [/^(?:kilo|chilo)[\s-]?watts?\b/iu, "kW"],
  [/^watts?\b/iu, "W"],
  [/^kilo[\s-]?ohms?\b/iu, "kΩ"],
  [/^mega[\s-]?ohms?\b/iu, "MΩ"],
  [/^ohms?\b/iu, "Ω"],
  [/^kilo[\s-]?hertz\b/iu, "kHz"],
  [/^hertz\b/iu, "Hz"],
  [/^(?:millimetr[oi]|millimet(?:er|re)s?)\b/iu, "mm"],
  [/^(?:centimetr[oi]|centimet(?:er|re)s?)\b/iu, "cm"],
  [/^(?:chilometr[oi]|kilomet(?:er|re)s?)\b/iu, "km"],
  [/^(?:metr[oi]|met(?:er|re)s?)\b/iu, "m"],
  [/^(?:chilogramm[oi]|chil[oi]|kilograms?)\b/iu, "kg"],
  [/^(?:gramm[oi]|grams?)\b/iu, "g"],
  [/^(?:litr[oi]|lit(?:er|re)s?)\b/iu, "l"],
  [/^(?:second[oi]|seconds?)\b/iu, "s"],
  [/^(?:minut[oi]|minutes?)\b/iu, "min"],
  [/^(?:or[ae]|hours?|stunden?|heures?|horas?)\b/iu, "h"],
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
const POWER = `\\s?[×x·⋅*]\\s?10(?:\\s?(?:\\^|\\*\\*)\\s?\\(?([+${DASHES}]?\\d{1,3})\\)?|([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|([${DASHES}]\\d{1,2})(?!\\d))|[eE]([+${DASHES}]?\\d{1,3})(?![\\p{L}\\d])`;
const QUANTITY = new RegExp(
  `(?<![\\p{L}\\d_]|\\d[.,])(${DIGITS})(?:${POWER})?(?:([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\\^([+${DASHES}]?\\d{1,3}))?`,
  "gu",
);
const SIGN = new RegExp(
  `(?:(±|\\+\\s?/\\s?[${DASHES}])\\s?|(?<![\\p{L}\\p{N})%°])(\\+|[${DASHES}])|(\u2212)\\s?|(?<![\\p{L}])(meno|minus|menos|moins|минус|мінус)\\s)$`,
  "iu",
);
const NAMED = new RegExp(`\\p{L}[+${DASHES}]{1,2}$`, "u");
const JOINS = new RegExp(
  `^\\s?(?:[${DASHES}/,;]|a|e|ed|o|to|and|or|y|et|und|bis)\\s?$|^\\s(?:a|e|ed|o|to|and|or|y|et|und|bis)\\s(?:[+${DASHES}])?$`,
  "iu",
);

/** Every quantity a text names. Digits that are part of a name (R1, QA77) are none. */
export function quantitiesIn(
  text: string,
  decimal = decimalOf(text),
): Quantity[] {
  const found: (Quantity & { from: number; to: number })[] = [];
  for (const match of text.matchAll(QUANTITY)) {
    const [whole, digits, caret, raised, flat, short, raisedAlone, caretAlone] =
      match;
    const at = match.index;
    // The exponent of the unit before: "m·s^-2".
    if (at < (found.at(-1)?.to ?? 0)) continue;
    let values = valuesOf(digits, decimal);
    if (values.length === 0) continue;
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
    const before = text.slice(Math.max(0, at - 8), at);
    const sign = SIGN.exec(before);
    const rest = text.slice(at + whole.length);
    const gap = /^[\s\u00a0\u202f]?/u.exec(rest)?.[0].length ?? 0;
    const unit = unitAt(rest.slice(gap, gap + 40));
    const end = at + whole.length + (unit ? gap + unit.length : 0);
    // C++17, UTF-8, IRF-540.
    if (!unit && NAMED.test(before)) continue;
    const bare = !unit && /^\s?[kKMGµμ](?![\p{L}\p{N}])/u.test(rest);
    found.push({
      written:
        `${sign ? sign[0].trim() : ""}${sign?.[4] ? " " : ""}${text.slice(at, end)}`.trim(),
      digits: whole,
      values,
      sign: !sign ? "" : sign[1] ? "±" : sign[2] === "+" ? "+" : "-",
      unit: unit?.unit ?? null,
      shared: false,
      doubtful:
        bare || /[×·⋅]\s?$/u.test(before) || /^\s?[×·⋅]\s?10\d/u.test(rest),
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
  return found;
}

const close = (a: number, b: number) =>
  a === b || Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));

function same(said: Quantity, page: Quantity): Found {
  const [mine, theirs] = [said.unit, page.unit];
  let sure = !(said.doubtful || page.doubtful);
  if (mine && theirs && mine.kind !== theirs.kind) {
    // The unit lent by the next number may not be its own.
    return (said.shared || page.shared) && equal(said, page, false) !== "absent"
      ? "unclear"
      : "absent";
  }
  const units = Boolean(mine && theirs);
  if (
    Boolean(mine) !== Boolean(theirs) &&
    !(said.shared && !theirs) &&
    !(page.shared && !mine)
  )
    sure = false;
  const came = equal(said, page, units);
  return came === "there" && !sure ? "unclear" : came;
}

function equal(said: Quantity, page: Quantity, units: boolean): Found {
  const value = (one: Quantity, of: number, turned: boolean) => {
    const signed = (one.sign === "-") === turned ? of : -of;
    return units && one.unit
      ? (signed + one.unit.offset) * one.unit.factor
      : signed;
  };
  const twice = said.values.length + page.values.length > 2;
  const alike =
    said.written.replace(/\s/g, "") === page.written.replace(/\s/g, "");
  for (const a of said.values) {
    for (const b of page.values) {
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
