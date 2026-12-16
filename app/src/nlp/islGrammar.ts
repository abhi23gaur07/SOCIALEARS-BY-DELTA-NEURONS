import type { IslBundle } from "../ml/islRecognizer";

export interface IslTranslation {
  glosses: string[];
  modality: "STATEMENT" | "YES_NO_Q" | "WH_Q" | "NEGATION";
  sentence: string;
}

const NUMBER_WORDS: Record<string, string> = {
  "0": "ZERO", "1": "ONE", "2": "TWO", "3": "THREE", "4": "FOUR",
  "5": "FIVE", "6": "SIX", "7": "SEVEN", "8": "EIGHT", "9": "NINE",
  "10": "ONE ZERO", "100": "ONE HUNDRED", "500": "FIVE HUNDRED", "1000": "ONE THOUSAND",
  "200": "TWO HUNDRED", "2000": "TWO THOUSAND"
};

const STOP_WORDS = new Set([
  "IS", "AM", "ARE", "WAS", "WERE", "THE", "A", "AN", "TO", "FOR", "OF", "IN", "ON", "AT",
  "IT", "THAT", "THIS", "DO", "DOES", "DID", "WILL", "WOULD", "CAN", "COULD", "SHOULD", "BE",
  "INTO", "FROM", "WITH", "ME", "SOME", "ANY", "RIGHT", "NOW"
]);

const WH_WORDS = new Set(["WHAT", "WHERE", "WHEN", "WHO", "HOW_MUCH", "HOW_MANY"]);

const SYNONYMS: Record<string, string> = {
  "RUPEE": "RUPEES",
  "RS": "RUPEES",
  "CASH": "MONEY",
  "AMOUNT": "MONEY",
  "PILL": "TABLET",
  "PILLS": "TABLET",
  "TABLETS": "TABLET",
  "MEDICINES": "MEDICINE",
  "HEADACHE": "HEAD PAIN",
  "FEVERISH": "FEVER",
  "COUGHING": "COUGH",
  "DOC": "DOCTOR",
  "THANKS": "THANK_YOU",
  "THANK": "THANK_YOU",
  "HI": "HELLO",
  "BYE": "THANK_YOU",
  "IDENTITY": "AADHAAR",
  "ID": "AADHAAR",
  "ADDHAR": "AADHAAR",
  "ADHAR": "AADHAAR",
  "AADHAR": "AADHAAR",
  "ADHAAR": "AADHAAR",
  "CHEQUE": "CHECK",
  "RUPAY": "RUPEES",
  "BANKING": "BANK",
  "COUNTER": "COUNTER",
  "INDIA": "INDIAN",
  "INDIANS": "INDIAN",
  "STATEMENT": "STATEMENT_DOC",
  "SIGNATURE": "SIGN",
  "SIGNING": "SIGN",
  "CANCELLED": "CANCEL",
  "BOOKING": "BOOK",
  "DELAYED": "DELAY",
  "LATE": "DELAY",
  "COST": "HOW_MUCH",
  "PRICE": "HOW_MUCH",
  "FARE": "HOW_MUCH",
  "LONG": "HOW_MUCH"
};

function expandNumbers(raw: string): string {
  // Convert ₹500 or Rs 500 or numbers
  let text = raw.replace(/₹\s*(\d+)/g, "$1 RUPEES").replace(/Rs\.?\s*(\d+)/gi, "$1 RUPEES");
  text = text.replace(/\b(\d+)\b/g, (_, num: string) => {
    if (NUMBER_WORDS[num]) return NUMBER_WORDS[num];
    if (num.length === 3 && num.endsWith("00")) {
      return `${NUMBER_WORDS[num[0]] ?? num[0]} HUNDRED`;
    }
    if (num.length === 4 && num.endsWith("000")) {
      return `${NUMBER_WORDS[num[0]] ?? num[0]} THOUSAND`;
    }
    return num.split("").map((d) => NUMBER_WORDS[d] ?? d).join(" ");
  });
  return text;
}

export function glossesToSentence(
  glosses: string[],
  modality: string,
  bundle: IslBundle | null
): string {
  if (!glosses.length) return "";
  const clean = glosses.map((g) => g.toUpperCase()).filter((g) => g !== "<BLANK>");
  if (!clean.length) return "";

  if (bundle?.grammar_templates) {
    // 1. Exact match
    const exact = bundle.grammar_templates.find(
      (t) =>
        t.glosses.length === clean.length &&
        t.glosses.every((g, i) => g === clean[i]) &&
        t.modality === modality
    );
    if (exact) return exact.sentence;

    // 2. Best Jaccard overlap match when >= 75% overlap
    let bestTpl: { sentence: string; score: number } | null = null;
    const cleanSet = new Set(clean);
    for (const t of bundle.grammar_templates) {
      const tSet = new Set(t.glosses);
      let inter = 0;
      for (const g of cleanSet) if (tSet.has(g)) inter++;
      const union = new Set([...cleanSet, ...tSet]).size || 1;
      let score = inter / union;
      if (t.modality === modality) score += 0.1;
      if (score >= 0.72 && (!bestTpl || score > bestTpl.score)) {
        bestTpl = { sentence: t.sentence, score };
      }
    }
    if (bestTpl) return bestTpl.sentence;
  }

  // 3. Rule-based ISL SOV -> Natural English fallback
  const pretty = clean.map((g) => g.replace(/_/g, " ").toLowerCase());
  const joined = pretty.join(" ");
  const cap = joined.charAt(0).toUpperCase() + joined.slice(1);

  if (modality === "YES_NO_Q") return `Do you ${joined}?`;
  if (modality === "WH_Q") return `${cap}?`;
  if (modality === "NEGATION") return `No — ${joined}.`;
  return `${cap}.`;
}

export function textToIslGloss(
  rawText: string,
  bundle: IslBundle | null
): IslTranslation {
  const trimmed = rawText.trim();
  if (!trimmed) {
    return { glosses: [], modality: "STATEMENT", sentence: "" };
  }

  const isQuestion = trimmed.endsWith("?");
  const normalized = expandNumbers(trimmed)
    .toUpperCase()
    .replace(/THANK\s+YOU/g, "THANK_YOU")
    .replace(/HOW\s+MUCH/g, "HOW_MUCH")
    .replace(/HOW\s+MANY/g, "HOW_MANY")
    .replace(/WHICH\s+PLATFORM/g, "PLATFORM WHERE")
    .replace(/WHAT\s+TIME/g, "TIME WHAT")
    .replace(/[^A-Z0-9_\s]/g, " ");

  const rawTokens = normalized.split(/\s+/).filter(Boolean);
  const vocabSet = new Set(bundle?.glosses ?? []);

  let modality: IslTranslation["modality"] = "STATEMENT";
  if (rawTokens.some((t) => t === "NOT" || t === "NO" || t === "NEVER" || t === "DONT" || t === "DOESNT")) {
    modality = "NEGATION";
  }

  const coreGlosses: string[] = [];
  const whTail: string[] = [];

  for (const tok of rawTokens) {
    if (STOP_WORDS.has(tok)) continue;
    const mapped = SYNONYMS[tok] ?? tok;
    for (const part of mapped.split(" ")) {
      if (WH_WORDS.has(part)) {
        modality = "WH_Q";
        whTail.push(part);
      } else if (vocabSet.size === 0 || vocabSet.has(part)) {
        coreGlosses.push(part);
      } else {
        // Fingerspelling fallback for unknown names / IFSC / medicine names
        coreGlosses.push(`FS:${part}`);
      }
    }
  }

  if (isQuestion && modality === "STATEMENT") {
    modality = whTail.length > 0 ? "WH_Q" : "YES_NO_Q";
  }

  // ISL SOV + WH-final reordering
  const reordered = [...coreGlosses, ...whTail];
  if (modality === "NEGATION" && !reordered.includes("NO") && !reordered.includes("NOT")) {
    reordered.push("NO");
  }

  return {
    glosses: reordered,
    modality,
    sentence: trimmed
  };
}
