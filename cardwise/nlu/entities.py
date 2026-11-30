"""Slot and entity extraction for the card advisor.

Handles messages that carry several details at once, e.g.
  "I spend about 40k a month, 15k of it on dining, and I'd pay up to 1000 as fee"
The approach is deliberately rule based: amounts are found first, then each
amount is attached to the nearest category or to the nearest cue word
(fee / income / spend). Amounts with no cue are returned as "bare" amounts and
the dialogue manager resolves them using conversation context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from cardwise import config
from cardwise.knowledge.catalog import normalise_alias

CATEGORY_LEXICON: Dict[str, List[str]] = {
    "dining": ["dining", "dine out", "dining out", "eating out", "eat out", "restaurant", "restaurants",
               "food delivery", "swiggy", "zomato", "cafe", "cafes", "food"],
    "groceries": ["grocery", "groceries", "supermarket", "supermarkets", "bigbasket", "blinkit", "kirana",
                  "vegetables"],
    "travel": ["travel", "travelling", "traveling", "flight", "flights", "hotel", "hotels", "airline", "airlines",
               "trip", "trips", "train tickets", "cab", "cabs", "uber", "ola"],
    "fuel": ["fuel", "petrol", "diesel", "petrol pump"],
    "online": ["online shopping", "shopping online", "online", "amazon", "flipkart", "myntra", "ecommerce",
               "e-commerce", "shopping"],
    "utilities": ["utility", "utilities", "bills", "electricity", "mobile recharge", "recharge", "recharges",
                  "broadband", "phone bill"],
    "international": ["international", "abroad", "overseas", "foreign"],
}
CATEGORY_LABEL = {"dining": "dining", "groceries": "groceries", "travel": "travel", "fuel": "fuel",
                  "online": "online shopping", "utilities": "bills/utilities", "international": "international",
                  "other": "other"}

NEGATORS = {"no", "not", "dont", "don't", "never", "rarely", "hardly", "without", "barely", "nothing"}
QUANTIFIERS = {"mostly", "mainly", "largely", "primarily", "majority", "usually", "generally", "which"}

MONEY_RE = re.compile(
    r"(?<![\w-])(?P<cur>rs\.?|inr)?\s*(?P<num>\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<unit>k|thousand|lakhs?|lacs?|l|lpa|crores?|cr)\b)?", re.I)
UNIT_MULT = {"k": 1_000, "thousand": 1_000, "l": 100_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
             "lacs": 100_000, "lpa": 100_000, "cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000}

APP_ID_RE = re.compile(r"\bAPP-\d{8}-[A-Z0-9]{6}\b", re.I)
SEGMENT_SPLIT_RE = re.compile(r",(?!\d)|[;\n]|\.(?=\s|$)|\band\b|\bbut\b|\bplus\b|\balso\b|\bwhile\b")

FEE_CUE_RE = re.compile(r"\b(fee|fees|charges?|joining|membership)\b|"
                        r"\bpay(?:ing)?\s+(?:up\s*to|upto|max(?:imum)?|at most|around|about|only)\b|"
                        r"\bfor (?:a|the) card\b")
INCOME_CUE_RE = re.compile(r"\b(earn|earns|earning|earnings|salary|income|take[- ]home|ctc|lpa|i make|in[- ]hand|net pay|paid)\b")
SPEND_CUE_RE = re.compile(r"\b(spend|spends|spending|spent|expenses?|use (?:my |the |a )?card|swipe|total|overall|budget)\b")
ANNUAL_RE = re.compile(r"\b(per annum|a year|per year|yearly|annually|annual(?! fee)|ctc|lpa|every year)\b|\bp\.?\s?a\b")

FEE_NONE_RES = [
    r"\b(no|zero|nil|without(?: any)?|free of)\s+(?:annual\s+|joining\s+|yearly\s+)?(?:fee|fees|charges)\b",
    r"\blifetime[- ]free\b", r"\bfee[- ]free\b", r"\bfree card\b", r"\bno[- ]fee\b",
    r"\b(?:don'?t|do not|won'?t|will not|can'?t|cannot|not)\s+(?:want to\s+|wish to\s+|like to\s+)?pay\s+(?:any|an|a)?\s*(?:annual\s+|joining\s+)?(?:fee|fees)\b",
]
FEE_LOW_RES = [r"\b(low|small|minimal|minimum|cheap|nominal|little)\s+(?:annual\s+)?(fee|fees|cost)\b",
               r"\b(fee|fees)\s+(?:should be|must be|to be|of)?\s*(low|small|minimal|cheap)\b"]
FEE_MED_RES = [r"\b(moderate|reasonable|medium|average|decent)\s+(?:annual\s+)?(fee|fees)\b",
               r"\bsome fee is (fine|ok|okay)\b", r"\bokay with (a|some) fee\b"]
FEE_ANY_RES = [r"\b(fee|fees)\s+(doesn'?t|does not|don'?t|do not)\s+matter\b",
               r"\b(don'?t|do not)\s+mind\s+(?:paying\s+)?(?:a|any|the)?\s*(?:high|higher|big)?\s*(?:annual\s+)?(fee|fees)\b",
               r"\bany fee\b", r"\b(fee|fees) (is|are) not an? (issue|problem|concern)\b",
               r"\bfee is no (issue|problem|bar)\b", r"\bno fee limit\b", r"\bno limit on (the )?fee\b"]

AFFIRM_RE = re.compile(r"^\s*(yes|yeah|yep|yup|ya|y|sure|ok|okay|confirm|confirmed|go ahead|proceed|please do|do it|"
                       r"submit|correct|absolutely|sounds good|of course|definitely)\b|\b(go ahead|please submit|"
                       r"submit it|yes please|confirm it|i confirm)\b")
DENY_RE = re.compile(r"^\s*(no|nope|nah|n|cancel|don'?t|do not|not now|stop|wait|hold on|never mind|nevermind)\b|"
                     r"\b(cancel|don'?t submit|do not submit|not now)\b")
CORRECTION_RE = re.compile(r"\b(actually|instead|rather|change|update|make it|correction|sorry|i meant|switch|"
                           r"scratch that|on second thought|not anymore)\b")
GENERAL_PATTERN_RE = re.compile(r"\b(evenly|spread (?:out|across)|no (?:particular|specific) (?:category|categor\w*)|"
                                r"across everything|all categories|mixed|a bit of everything|everything|"
                                r"general spends?|regular stuff|daily stuff)\b")

ORDINAL_WORDS = {"first": 1, "1st": 1, "top": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "last": -1}
ORDINAL_RES = [
    re.compile(r"\b(?:the\s+)?(first|1st|second|2nd|third|3rd|last|top)\s+(?:one|option|card|choice|pick|recommendation)\b"),
    re.compile(r"^\s*(?:the\s+)?(first|second|third|last|top)(?:\s+one)?\s*[.!]?\s*$"),
    re.compile(r"\b(?:apply|go|take|choose|pick|select|want|get|with|for)\b.*\bthe\s+(first|second|third|last|top)\b"),
]
ORDINAL_NUM_RES = [re.compile(r"\b(?:option|number|no\.|choice)\s*#?\s*([1-9])\b"), re.compile(r"#\s*([1-9])\b"),
                   re.compile(r"^\s*([1-3])\s*[.!]?\s*$")]

UNKNOWN_CARD_GENERIC = set("""
a an the this that which what best good credit new any my your one fee free travel fuel cashback rewards reward
shopping dining lifetime zero annual premium cheap low no first second third top last another other apply for
about compare with get want i me to of on suitable right single same debit card cards it its some all such
recommended suggested above cheaper better basic simple online grocery groceries visa mastercard rupay metal
platinum travel-friendly than and or between is are vs versus your our their like these those
""".split())


@dataclass
class CardMention:
    card_ids: List[str]
    alias: str
    start: int
    end: int

    @property
    def ambiguous(self) -> bool:
        return len(self.card_ids) > 1


@dataclass
class Entities:
    category_amounts: Dict[str, int] = field(default_factory=dict)
    mentioned_categories: List[str] = field(default_factory=list)
    excluded_categories: List[str] = field(default_factory=list)
    monthly_spend: Optional[int] = None
    fee_tolerance: Optional[int] = None
    monthly_income: Optional[int] = None
    wants_lounge: Optional[bool] = None
    general_pattern: bool = False
    bare_amounts: List[int] = field(default_factory=list)
    card_mentions: List[CardMention] = field(default_factory=list)
    unknown_card: Optional[str] = None
    ordinal: Optional[int] = None
    application_id: Optional[str] = None
    affirm: bool = False
    deny: bool = False
    correction_cue: bool = False

    def has_slot_info(self) -> bool:
        return bool(self.category_amounts or self.mentioned_categories or self.excluded_categories
                    or self.monthly_spend is not None or self.fee_tolerance is not None
                    or self.monthly_income is not None or self.wants_lounge is not None
                    or self.general_pattern or self.bare_amounts)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["card_mentions"] = [m.__dict__ for m in self.card_mentions]
        return d


def normalise(text: str) -> str:
    text = text.replace("\u20b9", " rs ").replace("\u2019", "'").replace("\u2018", "'")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"\b(rs|inr)\.\s*", r"\1 ", text)
    text = re.sub(r"\bper\s+month\b|\bp\.?\s?m\b\.?", " a month ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def parse_amounts(text: str) -> List[Tuple[int, int, int, bool]]:
    """Returns (value, start, end, is_annual_unit). Plain numbers below 100 without
    a currency or unit are ignored, so "option 2" or "3 cards" are not money."""
    out = []
    for m in MONEY_RE.finditer(text):
        nxt = text[m.end(): m.end() + 1]
        if nxt and (nxt.isalpha() or nxt == "%"):
            continue
        num = float(m.group("num").replace(",", ""))
        unit = (m.group("unit") or "").lower()
        value = num * UNIT_MULT.get(unit, 1)
        if not unit and not m.group("cur") and value < 100:
            continue
        out.append((int(round(value)), m.start("num") if not m.group("cur") else m.start(), m.end(), unit == "lpa"))
    return out


def find_card_mentions(text: str, alias_index: Sequence[Tuple[str, List[str]]]) -> Tuple[List[CardMention], str]:
    """Longest-alias-first matching. Returns the mentions and the text with those
    spans blanked out so card names don't leak into slot extraction
    (e.g. 'Kestrel Zero Fee' must not be read as 'zero fee')."""
    mentions: List[CardMention] = []
    work = text
    for alias, ids in alias_index:
        for m in re.finditer(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", work):
            mentions.append(CardMention(list(ids), alias, m.start(), m.end()))
            work = _blank(work, m.start(), m.end())
    mentions.sort(key=lambda m: m.start)
    return mentions, work


def _find_categories(seg: str) -> List[Tuple[str, int, int, bool]]:
    """(category, start, end, negated) inside a segment."""
    terms = sorted(((t, c) for c, ts in CATEGORY_LEXICON.items() for t in ts), key=lambda x: -len(x[0]))
    found = []
    taken = [False] * len(seg)
    for term, cat in terms:
        for m in re.finditer(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", seg):
            if any(taken[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            before = re.findall(r"[a-z']+", seg[:m.start()])[-3:]
            negated = any(w in NEGATORS or w.endswith("n't") for w in before)
            found.append((cat, m.start(), m.end(), negated))
    found.sort(key=lambda x: x[1])
    return found


def _gap_words(seg: str, a: int, b: int) -> List[str]:
    return re.findall(r"[a-z0-9']+", seg[min(a, b):max(a, b)])


def _nearest_cue(seg: str, start: int, end: int) -> Optional[str]:
    best, best_d = None, 10 ** 9
    for name, rx in (("fee", FEE_CUE_RE), ("income", INCOME_CUE_RE), ("spend", SPEND_CUE_RE)):
        for m in rx.finditer(seg):
            d = start - m.end() if m.end() <= start else m.start() - end
            d = max(d, 0)
            if d < best_d:
                best, best_d = name, d
    return best


def _qualitative_fee(text: str) -> Optional[int]:
    for level, patterns in (("none", FEE_NONE_RES), ("any", FEE_ANY_RES), ("medium", FEE_MED_RES), ("low", FEE_LOW_RES)):
        if any(re.search(p, text) for p in patterns):
            return config.FEE_LEVELS[level]
    return None


def _lounge(text: str) -> Optional[bool]:
    m = re.search(r"\blounges?\b", text)
    if not m:
        return None
    before = re.findall(r"[a-z']+", text[:m.start()])[-4:]
    after = text[m.end(): m.end() + 40]
    if any(w in NEGATORS or w.endswith("n't") for w in before):
        return False
    if re.search(r"^\s*(access\s+)?(is\s+|are\s+)?(not needed|not required|not important|isn'?t (needed|required|important)|"
                 r"doesn'?t matter|does not matter|is not a priority|not a priority)", after):
        return False
    return True


def _ordinal(text: str) -> Optional[int]:
    for rx in ORDINAL_RES:
        m = rx.search(text)
        if m:
            return ORDINAL_WORDS[m.group(1)]
    for rx in ORDINAL_NUM_RES:
        m = rx.search(text)
        if m:
            return int(m.group(1))
    return None


def _unknown_card(text: str) -> Optional[str]:
    for m in re.finditer(r"((?:[a-z][a-z'-]*\s+){1,2})cards?\b", text):
        words = [w for w in m.group(1).split() if w not in UNKNOWN_CARD_GENERIC]
        words = [w for w in words if not any(w == t for ts in CATEGORY_LEXICON.values() for t in ts)]
        if words:
            return " ".join(words)
    return None


def extract(text: str, alias_index: Sequence[Tuple[str, List[str]]]) -> Tuple[Entities, str, str]:
    """Returns (entities, normalised text, text with card names and ids removed)."""
    ent = Entities()
    norm = normalise(text)
    work = norm

    m = APP_ID_RE.search(work)
    if m:
        ent.application_id = m.group(0).upper()
        work = _blank(work, m.start(), m.end())

    ent.card_mentions, work = find_card_mentions(work, alias_index)
    ent.unknown_card = _unknown_card(work) if not ent.card_mentions else None
    ent.ordinal = _ordinal(work)
    ent.correction_cue = bool(CORRECTION_RE.search(work))
    ent.wants_lounge = _lounge(work)
    ent.general_pattern = bool(GENERAL_PATTERN_RE.search(work))
    qualitative_fee = _qualitative_fee(work)

    for seg in SEGMENT_SPLIT_RE.split(work):
        if not seg.strip():
            continue
        cats = _find_categories(seg)
        amounts = parse_amounts(seg)
        annual = bool(ANNUAL_RE.search(seg))
        used_cats = set()
        for value, a_start, a_end, lpa in amounts:
            target = None
            # nearest category with a short, quantifier-free gap and no other amount in between
            best = None
            for cat, c_start, c_end, negated in cats:
                if negated or cat in used_cats:
                    continue
                gap = _gap_words(seg, a_end, c_start) if c_start >= a_end else _gap_words(seg, c_end, a_start)
                if len(gap) > 3 or any(w in QUANTIFIERS for w in gap):
                    continue
                if any(re.fullmatch(r"\d[\d,.]*k?", w) for w in gap):
                    continue
                dist = abs(c_start - a_end) if c_start >= a_end else abs(a_start - c_end)
                if best is None or dist < best[0]:
                    best = (dist, cat)
            if best:
                target = ("cat", best[1])
                used_cats.add(best[1])
            else:
                cue = _nearest_cue(seg, a_start, a_end)
                if lpa:
                    cue = "income"
                target = (cue or "bare", None)

            kind, cat = target
            per_month = int(round(value / 12)) if (annual or lpa) else value
            if kind == "cat":
                ent.category_amounts[cat] = per_month
            elif kind == "fee":
                ent.fee_tolerance = value
            elif kind == "income":
                ent.monthly_income = per_month
            elif kind == "spend":
                ent.monthly_spend = per_month
            else:
                ent.bare_amounts.append(per_month)
        for cat, _s, _e, negated in cats:
            if negated:
                if cat not in ent.excluded_categories:
                    ent.excluded_categories.append(cat)
            elif cat not in ent.category_amounts and cat not in ent.mentioned_categories:
                ent.mentioned_categories.append(cat)

    # a category cannot be both excluded and mentioned in the same message
    ent.mentioned_categories = [c for c in ent.mentioned_categories if c not in ent.excluded_categories]
    if ent.fee_tolerance is None and qualitative_fee is not None:
        ent.fee_tolerance = qualitative_fee

    # "yes but make it 20k" is a correction, not a confirmation, so new details
    # always switch affirm/deny off and the manager re-confirms.
    has_info = ent.has_slot_info()
    ent.affirm = bool(AFFIRM_RE.search(work)) and not has_info
    ent.deny = bool(DENY_RE.search(work)) and not ent.affirm and not has_info
    return ent, norm, work
