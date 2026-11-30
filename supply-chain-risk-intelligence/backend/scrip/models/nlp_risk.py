"""NLP risk extraction from unstructured text (GDELT news titles, NOAA alert text).

Two extractors producing the same schema:
* `RuleExtractor`  – deterministic, offline: gazetteer NER (countries, demonyms, ports, chokepoints),
                     weighted risk taxonomy, negation / de-escalation handling, severity cues.
* `LLMExtractor`   – optional (SCRIP_ANTHROPIC_API_KEY): Claude returns strict JSON per text; falls back
                     to rules on any error. Same output schema, `extractor="llm"`.
Signals are aggregated into a per-country `news_intensity` (0..1, exponentially time-decayed) that
feeds the country risk index.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pandas as pd

from scrip.config import get_settings

log = logging.getLogger(__name__)

TAXONOMY: dict[str, list[tuple[str, float]]] = {
    "geopolitical": [(r"\bsanction", .8), (r"\bembargo", .9), (r"\btariff", .6), (r"\btrade war", .8),
                     (r"\bexport (?:ban|control|restriction)s?|\bbans? (?:\w+ )?exports?", .8), (r"\bmissile|\bairstrike|\bdrone attack", .9),
                     (r"\bwar\b|\binvasion\b|\bmilitary\b|\bblockade", .8), (r"\bcoup\b|\bunrest\b|\bprotests?\b", .6),
                     (r"\bhouthi|\bpiracy|\bseized? (?:a |the )?(?:ship|vessel|tanker)|\b(?:ship|vessel|tanker) (?:was )?seized", .9), (r"\bgeopolitic", .5)],
    "weather": [(r"\btyphoon|\bhurricane|\bcyclone", .9), (r"\bflood", .8), (r"\bdrought|\blow water", .7),
                (r"\bstorm\b|\bstorm surge|\bblizzard|\bheavy snow", .6), (r"\bearthquake|\btsunami", .9),
                (r"\bwildfire|\bheatwave|\bheat wave", .6), (r"\bfog\b", .3)],
    "economic": [(r"\binflation", .5), (r"\brecession", .7), (r"\bcurrency (?:crisis|collapse|plunge)|\bdevaluation", .7),
                 (r"\bbankrupt|\binsolven|\bchapter 11|\bliquidation", .9), (r"\bdefault(?:s|ed)?\b", .7),
                 (r"\bprice (?:surge|spike|hike)|\bcost(?:s)? (?:soar|surge|spike)", .5), (r"\bshortage", .7)],
    "logistics": [(r"\bport congestion|\bcongest", .7), (r"\bcontainer (?:shortage|backlog)", .7),
                  (r"\bshipping (?:delay|disruption)s?|\bdelays?\b", .5), (r"\bfreight rates?|\bspot rates?", .4),
                  (r"\breroute|\bdivert|\bcape of good hope", .7), (r"\bvessel|\bcontainer ship|\bcargo ship", .3),
                  (r"\bcanal\b", .4), (r"\bport (?:closure|closed|shut)", .9), (r"\bderail|\brail (?:disruption|halt)", .7),
                  (r"\bblank sailing", .6)],
    "labor": [(r"\bstrike|\bwalkout|\bwalk-out|\bindustrial action", .8), (r"\blabou?r (?:dispute|shortage|unrest)", .6),
              (r"\bunion\b|\bdockworkers?|\blongshore", .4), (r"\blockout", .7)],
    "industrial": [(r"\bfactory fire|\bplant fire|\bfire at\b|\bexplosion", .9), (r"\bproduction (?:halt|stop|cut)s?|\bcut production|\bidle (?:plants|factories|lines)|\boutput (?:suspended|halted|cut)", .8),
                   (r"\bshut(?:s|ting)? down|\bshutdown|\bsuspend(?:s|ed)? (?:production|operations)", .7),
                   (r"\brecall\b", .5), (r"\bsupplier\b|\bmanufacturer\b|\bsemiconductor|\bchip shortage", .4)],
    "cyber": [(r"\bransomware", .9), (r"\bcyber ?attack|\bhack(?:ed|ers)?\b|\bdata breach", .8), (r"\bit outage|\bsystem outage", .6)],
    "health": [(r"\blockdown|\boutbreak|\bpandemic|\bepidemic|\bquarantine", .7)],
}
ESCALATE = [(r"\bclos(?:e|ed|es|ure)\b|\bhalt|\bsuspend|\bshut", .15), (r"\bmajor\b|\bmassive\b|\bsevere\b|\brecord\b|\bworst\b", .1),
            (r"\bcategory [45]\b|\bsuper typhoon", .15), (r"\bindefinite|\bweeks\b|\bmonths\b", .1), (r"\bdeadly|\bkill", .1)]
DEESCALATE = [r"\breopen", r"\bresum(?:e|es|ed|ption)", r"\beas(?:e|es|ed|ing)\b", r"\bends?\b|\bended\b", r"\blift(?:s|ed)?\b",
              r"\bdeal reached|\bagreement reached|\bcalled off|\baverted|\bcancel(?:s|led)? (?:the )?strike", r"\brecover(?:y|s|ed)?\b"]
NEGATION = re.compile(r"\b(?:no|not|without|denies|deny|rules out|ruled out|averts?|averted)\b(?:\W+\w+){0,2}\W*$", re.I)

US_ABBR = re.compile(r"\bU\.?S\.?(?=\s|$)")  # case-sensitive "US"/"U.S."
CHOKEPOINT_PATTERNS = {
    "Suez Canal / Red Sea": r"\bsuez\b|\bred sea\b|\bbab[- ]el[- ]mandeb|\bhouthi",
    "Panama Canal": r"\bpanama canal",
    "Strait of Malacca": r"\bmalacca\b",
    "Taiwan Strait": r"\btaiwan strait",
    "Strait of Hormuz": r"\bhormuz",
    "Cape of Good Hope": r"\bcape of good hope",
}
ALIASES = {
    "USA": ["united states", "u.s.", "us ", "america", "american", "washington"], "CHN": ["china", "chinese", "beijing"],
    "GBR": ["united kingdom", "britain", "british", "uk "], "RUS": ["russia", "russian", "moscow"],
    "KOR": ["south korea", "korean", "seoul"], "PRK": ["north korea"], "IRN": ["iran", "iranian", "tehran"],
    "TWN": ["taiwan", "taiwanese"], "DEU": ["germany", "german"], "FRA": ["france", "french"], "JPN": ["japan", "japanese"],
    "IND": ["india", "indian"], "VNM": ["vietnam", "viet nam", "vietnamese"], "YEM": ["yemen", "yemeni", "houthi"],
    "EGY": ["egypt", "egyptian"], "UKR": ["ukraine", "ukrainian"], "ISR": ["israel", "israeli"],
    "MEX": ["mexico", "mexican"], "CAN": ["canada", "canadian"], "BRA": ["brazil", "brazilian"],
    "BGD": ["bangladesh"], "PAK": ["pakistan"], "TUR": ["turkey", "turkiye", "türkiye", "turkish"],
    "NLD": ["netherlands", "dutch"], "BEL": ["belgium", "belgian"], "SGP": ["singapore"], "MYS": ["malaysia"],
    "IDN": ["indonesia"], "THA": ["thailand", "thai"], "PHL": ["philippines", "philippine"], "AUS": ["australia", "australian"],
    "ZAF": ["south africa"], "PAN": ["panama"], "SAU": ["saudi"], "ARE": ["uae", "emirates", "dubai"],
    "PRI": ["puerto rico"], "HKG": ["hong kong"], "ESP": ["spain", "spanish"], "ITA": ["italy", "italian"],
}
PORT_ALIASES = {"CNSHA": "shanghai", "SGSIN": "singapore", "NLRTM": "rotterdam", "BEANR": "antwerp",
                "DEHAM": "hamburg", "USLAX": "los angeles", "USLGB": "long beach", "CNNGB": "ningbo",
                "CNSZX": "shenzhen", "KRPUS": "busan", "HKHKG": "hong kong", "AEJEA": "jebel ali",
                "USNYC": "new york", "USSAV": "savannah", "USHOU": "houston", "GBFXT": "felixstowe",
                "EGPSD": "port said", "LKCMB": "colombo", "INNSA": "nhava sheva", "VNSGN": "ho chi minh",
                "MYPKG": "port klang", "CNTAO": "qingdao", "PABLB": "balboa", "BRSSZ": "santos",
                "CAVAN": "vancouver", "DJJIB": "djibouti", "USSEA": "seattle", "MXZLO": "manzanillo"}
PORT_COUNTRY = {"CNSHA": "CHN", "SGSIN": "SGP", "NLRTM": "NLD", "BEANR": "BEL", "DEHAM": "DEU", "USLAX": "USA",
                "USLGB": "USA", "CNNGB": "CHN", "CNSZX": "CHN", "KRPUS": "KOR", "HKHKG": "HKG", "AEJEA": "ARE",
                "USNYC": "USA", "USSAV": "USA", "USHOU": "USA", "GBFXT": "GBR", "EGPSD": "EGY", "LKCMB": "LKA",
                "INNSA": "IND", "VNSGN": "VNM", "MYPKG": "MYS", "CNTAO": "CHN", "PABLB": "PAN", "BRSSZ": "BRA",
                "CAVAN": "CAN", "DJJIB": "DJI", "USSEA": "USA", "MXZLO": "MEX"}
CHOKE_COUNTRY = {"Suez Canal / Red Sea": "EGY", "Panama Canal": "PAN", "Strait of Malacca": "MYS",
                 "Taiwan Strait": "TWN", "Strait of Hormuz": "IRN", "Cape of Good Hope": "ZAF"}


@dataclass
class Extraction:
    category: str
    severity: float
    confidence: float
    iso3: str | None
    port_locode: str | None
    chokepoint: str | None
    extractor: str
    evidence: str


class RuleExtractor:
    name = "rules_v1"

    def __init__(self):
        from scrip.ingestion import worldbank as wb
        meta = wb.load_country_metadata()
        names = {r.iso3: [str(r.name).lower()] for r in meta.itertuples()}
        for k, v in ALIASES.items():
            names.setdefault(k, []).extend(v)
        self.country_patterns = [(iso, re.compile(r"(?<![a-z])(?:" + "|".join(re.escape(n.strip()) for n in ns if len(n.strip()) > 2)
                                  + r")(?![a-z])", re.I)) for iso, ns in names.items()]
        aliases = dict(PORT_ALIASES)
        self.port_country = dict(PORT_COUNTRY)
        try:
            from scrip.ingestion import geo
            for r in geo.load_all_ports().query("is_major").itertuples():
                nm = re.split(r"[(/,]", str(r.name))[0].strip().lower()
                if len(nm) > 3 and r.locode not in aliases:
                    aliases[r.locode] = nm
                    self.port_country.setdefault(r.locode, r.iso3)
        except Exception:  # noqa: BLE001 - gazetteer degrades to the built-in list
            pass
        self.port_patterns = [(lc, re.compile(r"\b" + re.escape(n) + r"\b", re.I)) for lc, n in aliases.items()]
        self.tax = {c: [(re.compile(p, re.I), w) for p, w in pats] for c, pats in TAXONOMY.items()}
        self.esc = [(re.compile(p, re.I), w) for p, w in ESCALATE]
        self.deesc = [re.compile(p, re.I) for p in DEESCALATE]
        self.choke = {k: re.compile(p, re.I) for k, p in CHOKEPOINT_PATTERNS.items()}

    def entities(self, text: str) -> tuple[list[str], list[str], list[str]]:
        t = f" {text} "
        first_pos: dict[str, int] = {}
        for iso, p in self.country_patterns:
            m = p.search(t)
            if m:
                first_pos[iso] = m.start()
        us = US_ABBR.search(t)
        if us:
            first_pos["USA"] = min(first_pos.get("USA", us.start()), us.start())
        countries = sorted(first_pos, key=first_pos.get)  # earliest mention first (usually the actor/location)
        pp = {lc: m.start() for lc, p in self.port_patterns if (m := p.search(t))}
        ports = sorted(pp, key=pp.get)
        chokes = [k for k, p in self.choke.items() if p.search(t)]
        return countries, ports, chokes

    def extract(self, text: str) -> list[Extraction]:
        if not text or not text.strip():
            return []
        scores: dict[str, float] = {}
        hits: dict[str, list[str]] = {}
        for cat, pats in self.tax.items():
            for p, w in pats:
                for m in p.finditer(text):
                    if NEGATION.search(text[max(0, m.start() - 30):m.start()]):
                        continue  # "no strike", "rules out new tariffs"
                    scores[cat] = 1 - (1 - scores.get(cat, 0)) * (1 - w)   # noisy-OR of cue weights
                    hits.setdefault(cat, []).append(m.group(0))
        countries, ports, chokes = self.entities(text)
        if chokes:
            scores["logistics"] = 1 - (1 - scores.get("logistics", 0)) * 0.4
            hits.setdefault("logistics", []).extend(chokes)
        if not scores:
            return []
        esc = sum(w for p, w in self.esc if p.search(text))
        deesc = any(p.search(text) for p in self.deesc)
        out = []
        top = max(scores.values())
        for cat, sc in sorted(scores.items(), key=lambda kv: -kv[1]):
            if sc < 0.45 or sc < 0.6 * top:
                continue
            sev = min(1.0, 0.35 + 0.5 * sc + esc)
            if deesc:
                sev *= 0.4
            conf = min(0.95, 0.45 + 0.35 * sc + (0.1 if countries or ports or chokes else -0.15))
            iso = countries[0] if countries else (self.port_country.get(ports[0]) if ports else
                                                  CHOKE_COUNTRY.get(chokes[0]) if chokes else None)
            out.append(Extraction(cat, round(sev, 3), round(conf, 3), iso, ports[0] if ports else None,
                                  chokes[0] if chokes else None, self.name, ", ".join(dict.fromkeys(hits[cat]))[:200]))
        return out


class LLMExtractor:
    name = "llm"
    PROMPT = ("You extract supply-chain disruption risk from a news headline. Reply with ONLY a JSON list. "
              "Each item: {\"category\": one of [geopolitical, weather, economic, logistics, labor, industrial, cyber, health], "
              "\"severity\": 0-1 (impact on global supply chains if true), \"confidence\": 0-1 (that the text reports a real, "
              "current disruption), \"iso3\": ISO3 of the most affected country or null, \"chokepoint\": one of "
              f"{list(CHOKEPOINT_PATTERNS)} or null}}. Return [] if the text is not about a supply-chain risk.\n\nHeadline: ")

    def __init__(self):
        self.key = get_settings().anthropic_api_key
        self.model = get_settings().llm_model
        self.fallback = RuleExtractor()

    def extract(self, text: str) -> list[Extraction]:
        if not self.key:
            return self.fallback.extract(text)
        import httpx
        try:
            r = httpx.post("https://api.anthropic.com/v1/messages", timeout=30,
                           headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                           json={"model": self.model, "max_tokens": 400,
                                 "messages": [{"role": "user", "content": self.PROMPT + text}]})
            r.raise_for_status()
            raw = r.json()["content"][0]["text"]
            items = json.loads(raw[raw.find("["): raw.rfind("]") + 1])
            out = []
            for it in items:
                if it.get("category") not in TAXONOMY:
                    continue
                out.append(Extraction(it["category"], float(it.get("severity", .5)), float(it.get("confidence", .5)),
                                      it.get("iso3"), None, it.get("chokepoint"), self.name, text[:200]))
            return out
        except Exception as e:  # noqa: BLE001
            log.warning("LLM extraction failed (%s); using rules", e)
            return self.fallback.extract(text)


def get_extractor():
    return LLMExtractor() if get_settings().anthropic_api_key else RuleExtractor()


NOAA_SEVERITY = {"Extreme": 1.0, "Severe": 0.75, "Moderate": 0.5, "Minor": 0.25}


def signals_from_news(articles: pd.DataFrame, extractor=None) -> pd.DataFrame:
    ex = extractor or get_extractor()
    rows = []
    for a in articles.itertuples():
        for e in ex.extract(a.title):
            rows.append({"source_kind": "news", "source_ref": a.url, "text": a.title,
                         "published_at": a.published_at, **asdict(e)})
    return pd.DataFrame(rows)


def signals_from_weather(alerts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in alerts.itertuples():
        area = (a.area_desc or "")
        iso = "PRI" if "Puerto Rico" in area else "USA"
        rows.append({"source_kind": "weather", "source_ref": a.id, "text": a.headline or a.event,
                     "published_at": a.onset, "category": "weather",
                     "severity": NOAA_SEVERITY.get(a.severity, 0.4), "confidence": 0.95 if a.certainty in
                     ("Observed", "Likely") else 0.7, "iso3": iso, "port_locode": None, "chokepoint": None,
                     "extractor": "noaa_structured", "evidence": a.event})
    return pd.DataFrame(rows)


def country_intensity(signals: pd.DataFrame, half_life_days: float = 7.0, now: datetime | None = None) -> pd.DataFrame:
    if signals is None or not len(signals):
        return pd.DataFrame(columns=["iso3", "news_intensity", "weather_alerts", "n_signals"])
    now = now or datetime.now(timezone.utc)
    s = signals.dropna(subset=["iso3"]).copy()
    ts = pd.to_datetime(s["published_at"], utc=True, errors="coerce").fillna(pd.Timestamp(now))
    age = (pd.Timestamp(now) - ts).dt.total_seconds() / 86400
    s["w"] = s["severity"] * s["confidence"] * (0.5 ** (age.clip(lower=0) / half_life_days))
    g = s.groupby("iso3").agg(raw=("w", "sum"), n_signals=("w", "size"),
                              weather_alerts=("source_kind", lambda x: int((x == "weather").sum())))
    g["news_intensity"] = 1 - (g["raw"] / 3.0).map(lambda v: math.exp(-v))
    return g.reset_index()[["iso3", "news_intensity", "weather_alerts", "n_signals"]]


def evaluate(path=None) -> dict:
    """Score the extractor on the author-written fixture (a regression test, not real-world accuracy)."""
    from pathlib import Path
    p = Path(path) if path else Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "nlp_eval_headlines.json"
    items = json.loads(p.read_text())["items"]
    ex = RuleExtractor()
    tp = fp = fn = 0
    det_tp = det_fp = det_fn = det_tn = 0
    iso_ok = iso_n = 0
    deesc_ok = deesc_n = 0
    per_cat: dict[str, dict[str, int]] = {}
    for it in items:
        got = ex.extract(it["text"])
        pred = {g.category for g in got}
        gold = set(it["categories"])
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
        for c in pred | gold:
            d = per_cat.setdefault(c, {"tp": 0, "fp": 0, "fn": 0})
            d["tp"] += c in pred and c in gold; d["fp"] += c in pred and c not in gold; d["fn"] += c in gold and c not in pred
        if gold and pred: det_tp += 1
        elif gold and not pred: det_fn += 1
        elif pred and not gold: det_fp += 1
        else: det_tn += 1
        if gold and it.get("iso3") and got:
            iso_n += 1; iso_ok += any(g.iso3 == it["iso3"] for g in got)
        if it.get("deescalation") and got:
            deesc_n += 1; deesc_ok += max(g.severity for g in got) < 0.45
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"n_items": len(items), "category_micro_precision": prec, "category_micro_recall": rec,
            "category_micro_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "risk_detection": {"tp": det_tp, "fp": det_fp, "fn": det_fn, "tn": det_tn,
                               "accuracy": (det_tp + det_tn) / len(items)},
            "country_attribution_accuracy": iso_ok / max(iso_n, 1),
            "deescalation_handled": f"{deesc_ok}/{deesc_n}", "per_category": per_cat,
            "caveat": "Author-written fixture of 40 headlines; indicates behaviour, not field accuracy."}
