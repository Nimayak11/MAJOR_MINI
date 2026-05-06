import re


MULTI_CHAR_MAPPING = {
    'd͡ʒ':  'jj',
    't͡ʃ':  'ch',
    'kʰ':   'kh',
    'gʰ':   'gh',
    'pʰ':   'ph',
    'bʰ':   'bh',
    'ʈʰ':   'tth',
    'ɖʰ':   'ddh',
    'tʰ':   'th',
    'dʰ':   'dh',
    'aː':   'aa',
    'iː':   'ii',
    'uː':   'uu',
    'eː':   'ee',
    'oː':   'oo',
    'æː':   'aa',   # æː → aa (close enough for Hindi)
    'ɑː':   'aa',   # Urdu open-back long vowel → aa
    't̪':    't',    # ت Urdu dental t
    'd̪':    'd',    # د Urdu dental d
    'd̤':   'd',
    't̤':   't',
}

SINGLE_CHAR_MAPPING = {
    'ɦ':  'h',      # ह  ← was being silently dropped
    'ɽ':  'r',      # ड़ / ढ़
    'ɳ':  'n',      # ण
    'ɲ':  'n',      # ञ
    'ŋ':  'ng',     # ङ / anusvara before velars
    'ʈ':  'tt',     # ट
    'ɖ':  'dd',     # ड
    'ʂ':  'S',      # ष  → internal token S, expanded to 'sh' by tokenizer
    'ʃ':  'S',      # श  → internal token S, expanded to 'sh' by tokenizer
    'ʒ':  'z',      # ज़ variant
    'ɡ':  'g',      # IPA ɡ (different codepoint from ASCII g — common Epitran quirk)
    'x':  'kh',     # خ / ख़
    'q':  'k',      # ق
    'f':  'f',      # फ़
    'z':  'z',      # ज़
    'ʁ':  'r',      # غ
    'ɣ':  'g',      # غ variant → g
    'ʔ':  '',       # glottal stop — strip
    't̪':  't',      # Urdu dental t (ت)
    'd̪':  'd',      # Urdu dental d (د)
    'ə':  'a',      # schwa
    'ɪ':  'i',
    'ʊ':  'u',
    'ɔ':  'o',
    'ɛ':  'e',
    'æ':  'a',      # æ (appears in your data) → a
    'ɑ':  'a',      # Urdu open back vowel → a (was producing zero tokens)
    'ː':  '',
}

EPITRAN_URDU_LEAK = {
    '\u06C1': 'h',   # ہ  he goal      → /h/  (ہے، ہیں، ہم)
    '\u06A9': 'k',   # ک  kaf          → /k/  (کا، کی)
    '\u06CC': 'i',   # ی  ye           → /i/  (کی، رہی، میں)
    '\u06BE': 'h',   # ھ  do chashmi   → /h/  aspiration component (بھی)
    '\u06D2': 'e',   # ے  bari ye      → /e/  (word-final)
}

STRIP_PATTERN = re.compile(
    r'[̤̥̩̃̈̄।!?,\.\-\"\'\u0964\u0965'']'  # nasalisation, breathy, punct, danda
    r'|[ऑ]'                                   # stray Devanagari in your data
    r'|[\u0900-\u097F]'                        # any remaining Devanagari
    r'|[\u0600-\u06FF]'                        # any remaining Arabic/Urdu script
    r'|[،؟۔◌ٔٓ]'                              # Urdu punctuation
    r'|[\u0610-\u061A\u064B-\u065F]'          # Arabic diacritics (harakat)
)

TOKENIZER = re.compile(r"""
    jj|ch|

    S|

    tth|ddh|
    kh|gh|ph|bh|th|dh|

    tt|dd|

    ng|

    aa|ii|uu|ee|oo|

    [a-z]
""", re.VERBOSE)



def clean_ipa(text: str) -> str:
    """Strip stress markers, punctuation, stray script, normalise spaces."""
    text = text.strip()
    text = re.sub(r"[ˈˌ]", "", text)       # stress markers
    result = ""
    for ch in text:
        result += EPITRAN_URDU_LEAK.get(ch, ch)
    text = result
    text = STRIP_PATTERN.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def apply_mapping(ipa_word: str) -> str:
    """Convert IPA symbols → phoneme labels. Multi-char replacements first."""
    for src, tgt in MULTI_CHAR_MAPPING.items():
        ipa_word = ipa_word.replace(src, tgt)
    result = ""
    for ch in ipa_word:
        result += SINGLE_CHAR_MAPPING.get(ch, ch)
    return result


def tokenize(mapped_word: str) -> list[str]:
    """Split a mapped phoneme string into a list of phoneme tokens."""
    tokens = TOKENIZER.findall(mapped_word)
    return ['sh' if t == 'S' else t for t in tokens]


def process_ipa_word(ipa_word: str) -> list[str]:
    """Full pipeline for a single IPA word."""
    mapped = apply_mapping(ipa_word)
    return tokenize(mapped)


def process_ipa_sentence(ipa_sentence: str) -> list[list[str]]:
    """
    Process a full IPA sentence (space-separated words).
    Returns a list of token lists, one per word.
    """
    cleaned = clean_ipa(ipa_sentence)
    return [process_ipa_word(w) for w in cleaned.split() if w]


def to_mfa_line(word: str, tokens: list[str]) -> str:
    return f"{word}\t{' '.join(tokens)}"