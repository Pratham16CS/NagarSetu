from __future__ import annotations

import re
from dataclasses import dataclass

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

MARATHI_MARKERS = {
    "आहे", "आहेत", "नाही", "आमच्या", "रस्त्यावर", "परिसरात", "दिवसांपासून",
    "पाणी", "येत", "साचले", "झाली", "झाले", "गटार", "तुंबले", "खड्डे",
    "करा", "पाठवा", "म्हणजे", "खूप", "वाढला", "बंद", "पडले", "तुटले",
    "नळातून", "कचराकुंडी", "धूर", "फवारणी", "विजेच्या", "माहिती", "गाडी", "आली",
}

HINDI_MARKERS = {
    "है", "हैं", "नहीं", "हमारे", "इलाके", "दिनों", "सड़क", "पिछले", "से",
    "रहा", "रही", "गया", "गई", "हो", "बहुत", "नाली", "कूड़ेदान", "करवाएं",
    "कचरा", "गाड़ी", "पीने", "खंभे", "बिजली", "आवारा", "लोगों", "तुरंत",
}

HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "mein", "pe", "paani", "gaya", "gayi", "bhar",
    "raha", "rahi", "bahut", "gaddhe", "gadda", "khadda", "kachra", "gaadi",
    "nali", "nullah", "saamne", "karwao", "aaj", "din", "band", "khula",
    "toota", "latak", "pareshani", "badboo", "machhar", "gali", "rasta",
    "bhi", "se", "aur",
}

HELPLINE_ENGLISH_PREFIXES = (
    "as per caller",
    "caller reports",
    "complainant states",
    "citizen informs",
)

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "saat": 7,
    "एक": 1, "दोन": 2, "दो": 2, "तीन": 3, "चार": 4, "पाच": 5, "पांच": 5, "पाँच": 5,
    "सहा": 6, "सात": 7, "आठ": 8, "दहा": 10, "दस": 10,
}

DURATION_PATTERNS = [
    (re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s*[-]?\s*days?\b", re.I), 1),
    (re.compile(r"\b(\d+|one|two|three|four|five|a|an)\s*[-]?\s*weeks?\b", re.I), 7),
    (re.compile(r"\b(\d+|one|two|three|a)\s*[-]?\s*months?\b", re.I), 30),
    (re.compile(r"\b(\d+|ek|do|teen|char|paanch|panch|saat)\s*din(?:on|o)?\b", re.I), 1),
    (re.compile(r"\b(\d+|ek|do|teen)\s*haft[ea]?\b", re.I), 7),
    (re.compile(r"\b(\d+|ek|do)\s*mahin[ea]?\b", re.I), 30),
    (re.compile(r"(\d+|एक|दोन|दो|तीन|चार|पाच|पांच|पाँच|सहा|सात|आठ|दहा|दस)\s*(?:दिवस|दिवसांपासून|दिवसांपूर्वी|दिन|दिनों)"), 1),
    (re.compile(r"(\d+|एक|दोन|दो|तीन)\s*(?:आठवडा|आठवड्यांपासून|आठवडे|हफ्ते|हफ्ता|हफ्तों)"), 7),
    (re.compile(r"(\d+|एक|दोन|दो)\s*(?:महिना|महिन्यांपासून|महीने|महीनों)"), 30),
]

RELATIVE_TERMS = [
    (re.compile(r"\b(?:yesterday|kal\s+se|कल\s+से|कालपासून)\b", re.I), 1),
    (re.compile(r"\b(?:since\s+last\s+week|last\s+week|pichle\s+hafte|गेल्या\s+आठवड्यापासून|पिछले\s+हफ्ते)\b", re.I), 7),
    (re.compile(r"\b(?:since\s+morning|today|aaj\s+se|आजपासून|सकाळपासून|आज\s+से)\b", re.I), 1),
]

SCRIPT_RANGES = [
    ("Tamil", 0x0B80, 0x0BFF),
    ("Bengali", 0x0980, 0x09FF),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Gurmukhi (Punjabi)", 0x0A00, 0x0A7F),
    ("Odia", 0x0B00, 0x0B7F),
    ("Arabic/Urdu", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
]

LANG_CODE_MAP = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "hi-en": "Hinglish",
    "ta": "Tamil",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "te": "Telugu",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "or": "Odia",
    "ur": "Urdu",
}


@dataclass
class ParsedMetadata:
    detected_script: str
    detected_language: str
    language_code: str
    duration_days: int | None
    duration_match: str | None


def normalize_digits(text: str) -> str:
    return text.translate(DEVANAGARI_DIGITS)


def detect_script_and_language(text: str, hint_code: str | None = None) -> tuple[str, str, str]:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break

    if counts:
        dominant_script = max(counts, key=counts.get)
        if dominant_script == "Devanagari":
            tokens = set(re.findall(r"[\u0900-\u097F]+", text))
            mr_hits = len(tokens & MARATHI_MARKERS)
            hi_hits = len(tokens & HINDI_MARKERS)
            if "ळ" in text:
                mr_hits += 2
            if mr_hits > hi_hits:
                return ("Devanagari", "Marathi", "mr")
            if hi_hits > mr_hits:
                return ("Devanagari", "Hindi", "hi")
            if hint_code in ("mr", "hi"):
                return ("Devanagari", LANG_CODE_MAP[hint_code], hint_code)
            return ("Devanagari", "Hindi/Marathi", "hi")

        script_to_lang = {
            "Tamil": ("Tamil", "ta"),
            "Bengali": ("Bengali", "bn"),
            "Gujarati": ("Gujarati", "gu"),
            "Kannada": ("Kannada", "kn"),
            "Telugu": ("Telugu", "te"),
            "Malayalam": ("Malayalam", "ml"),
            "Gurmukhi (Punjabi)": ("Punjabi", "pa"),
            "Odia": ("Odia", "or"),
            "Arabic/Urdu": ("Urdu", "ur"),
        }
        lang_name, lang_code = script_to_lang[dominant_script]
        return (dominant_script, lang_name, lang_code)

    # English 1916 helpline operator logs are always English regardless of caller language hint
    lower_txt = text.strip().lower()
    if lower_txt.startswith(HELPLINE_ENGLISH_PREFIXES):
        return ("Latin", "English", "en")

    latin_tokens = set(re.findall(r"[a-z]+", lower_txt))
    hinglish_hits = len(latin_tokens & HINGLISH_MARKERS)
    if hinglish_hits >= 2 or hint_code == "hi-en":
        return ("Latin", "Hinglish", "hi-en")
    if hint_code and hint_code in LANG_CODE_MAP and hint_code not in ("hi", "mr"):
        return ("Latin", LANG_CODE_MAP[hint_code], hint_code)
    return ("Latin", "English", "en")


def extract_duration_days(text: str) -> tuple[int | None, str | None]:
    norm = normalize_digits(text)
    for pattern, multiplier in DURATION_PATTERNS:
        m = pattern.search(norm)
        if m:
            raw_num = m.group(1).lower()
            val = int(raw_num) if raw_num.isdigit() else WORD_NUMBERS.get(raw_num)
            if val is not None:
                return (min(val * multiplier, 365), m.group(0))

    for pattern, days in RELATIVE_TERMS:
        m = pattern.search(norm)
        if m:
            return (days, m.group(0))

    return (None, None)


def parse_complaint_metadata(text: str, hint_code: str | None = None) -> ParsedMetadata:
    script, lang, code = detect_script_and_language(text, hint_code=hint_code)
    duration_days, duration_match = extract_duration_days(text)
    return ParsedMetadata(
        detected_script=script,
        detected_language=lang,
        language_code=code,
        duration_days=duration_days,
        duration_match=duration_match,
    )