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
    'æː':   'aa',                                     
    'ɑː':   'aa',                                   
    't̪':    't',                     
    'd̪':    'd',                     
    'd̤':   'd',
    't̤':   't',
}

SINGLE_CHAR_MAPPING = {
    'ɦ':  'h',                                       
    'ɽ':  'r',               
    'ɳ':  'n',         
    'ɲ':  'n',         
    'ŋ':  'ng',                                 
    'ʈ':  'tt',        
    'ɖ':  'dd',        
    'ʂ':  'S',                                                            
    'ʃ':  'S',                                                            
    'ʒ':  'z',                  
    'ɡ':  'g',                                                                       
    'x':  'kh',             
    'q':  'k',         
    'f':  'f',          
    'z':  'z',          
    'ʁ':  'r',         
    'ɣ':  'g',                     
    'ʔ':  '',                             
    't̪':  't',                         
    'd̪':  'd',                         
    'ə':  'a',             
    'ɪ':  'i',
    'ʊ':  'u',
    'ɔ':  'o',
    'ɛ':  'e',
    'æ':  'a',                                    
    'ɑ':  'a',                                                            
    'ː':  '',
}

EPITRAN_URDU_LEAK = {
    '\u06C1': 'h',                                         
    '\u06A9': 'k',                                    
    '\u06CC': 'i',                                          
    '\u06BE': 'h',                                                      
    '\u06D2': 'e',                                        
}

STRIP_PATTERN = re.compile(
    r'[̤̥̩̃̈̄।!?,\.\-\"\'\u0964\u0965'']'                                       
    r'|[ऑ]'                                                                  
    r'|[\u0900-\u097F]'                                                  
    r'|[\u0600-\u06FF]'                                                          
    r'|[،؟۔ٔٓ]'                                                
    r'|[\u0610-\u061A\u064B-\u065F]'                                       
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
    text = re.sub(r"[ˈˌ]", "", text)                       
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