"""
process_csv.py

Reads hi_with_ipa_epitran.csv and ur_with_ipa_epitran.csv,
builds one MFA-compatible pronunciation dictionary per language.

Output format (tab-separated, one entry per unique word):
    word    p h o n e m e s
"""

import re
import pandas as pd
from ipa_normalizer import clean_ipa, process_ipa_word, to_mfa_line

PUNCT_ONLY = re.compile(r'^[\u0021-\u002F\u003A-\u0040\u005B-\u0060\u007B-\u007E\u0964\u0965،؟۔\'\"]+$')

FILES = {
    "hindi": {
        "csv":  "data/hindi/ipa/hi_with_ipa_epitran.csv",
        "out":  "hindi_dict.txt",
    },
    "urdu": {
        "csv":  "data/urdu/ipa/ur_with_ipa_epitran.csv",
        "out":  "urdu_dict.txt",
    },
}


def build_dict(csv_path: str, out_path: str, lang: str):
    df = pd.read_csv(csv_path)

    dict_map   = {}                                     
    skipped    = 0
    bad_rows   = []

    for _, row in df.iterrows():
        sentence    = str(row["sentence"]).strip()
        ipa_raw     = str(row["ipa"]).strip()

        ipa_clean   = clean_ipa(ipa_raw)

        words       = [w for w in sentence.split() if not PUNCT_ONLY.match(w)]
        ipa_words   = ipa_clean.split()

        if len(words) != len(ipa_words):
            skipped += 1
            bad_rows.append({
                "sentence": sentence,
                "ipa":      ipa_raw,
                "words":    len(words),
                "ipa_wds":  len(ipa_words),
            })
            continue

        for word, ipa_word in zip(words, ipa_words):
            if word in dict_map:
                continue                                           

            tokens = process_ipa_word(ipa_word)

            if not tokens:
                print(f"  [WARN] zero tokens: word={word!r}  ipa={ipa_word!r}")
                continue

            dict_map[word] = tokens

    with open(out_path, "w", encoding="utf-8") as f:
        for word, tokens in sorted(dict_map.items()):
            f.write(to_mfa_line(word, tokens) + "\n")

    print(f"\n{''*50}")
    print(f"[{lang.upper()}] Dictionary written → {out_path}")
    print(f"  Unique words : {len(dict_map)}")
    print(f"  Rows skipped : {skipped} / {len(df)}  (word/IPA count mismatch)")

    if bad_rows:
        import json
        bad_path = out_path.replace(".txt", "_skipped.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            json.dump(bad_rows, f, ensure_ascii=False, indent=2)
        print(f"  Skipped rows → {bad_path}")

    return dict_map


if __name__ == "__main__":
    for lang, cfg in FILES.items():
        build_dict(cfg["csv"], cfg["out"], lang)