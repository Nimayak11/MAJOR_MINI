from pathlib import Path
import csv
import re

ALIGNMENT_DIRS = [Path("alignment/hindi"), Path("alignment/urdu")]
WAV_DIRS = [Path("data/raw/hindi.wav"), Path("data/raw/urdu.wav")]
LAB_DIRS = [Path("data/raw/hindi.lab"), Path("data/raw/urdu.lab")]
PUNCT_PATTERN = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@[\]^_`{|}~।،؟۔]+")


def normalize_ipa_sentence(text: str) -> str:
    text = text.strip()
    text = PUNCT_PATTERN.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def write_lab_file(lab_dir: Path, stem: str, ipa_sentence: str) -> None:
    lab_dir.mkdir(parents=True, exist_ok=True)
    out_path = lab_dir / f"{stem}.lab"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(ipa_sentence)
    print(f"Wrote {out_path}")


def load_ipa_dict(csv_path: Path) -> dict:
    ipa_dict = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [name.lstrip('\ufeff') for name in reader.fieldnames]
        for row in reader:
            path_value = row.get("path") or row.get("audio") or ""
            sentence = row.get("sentence", "")
            if not path_value or not sentence:
                continue
            stem = Path(path_value).stem
            sentence_clean = normalize_ipa_sentence(sentence)
            if sentence_clean:
                ipa_dict[stem] = sentence_clean
    print(f"Loaded {len(ipa_dict)} entries")
    return ipa_dict


def process_wav_dir(wav_dir: Path, lab_dir: Path, ipa_dict: dict) -> int:
    written = 0
    for wav_path in wav_dir.glob("*.wav"):
        stem = wav_path.stem
        if stem in ipa_dict:
            write_lab_file(lab_dir, stem, ipa_dict[stem])
            written += 1
    return written


def main() -> None:
    total = 0
    for alignment_dir, wav_dir, lab_dir in zip(ALIGNMENT_DIRS, WAV_DIRS, LAB_DIRS):
        if not alignment_dir.exists():
            print(f"Warning: alignment directory not found: {alignment_dir}")
            continue
        ipa_dict = {}
        for csv_path in sorted(alignment_dir.glob("*.csv")):
            print(f"Loading {csv_path}")
            ipa_dict.update(load_ipa_dict(csv_path))
        print(f"Processing {wav_dir}")
        written = process_wav_dir(wav_dir, lab_dir, ipa_dict)
        total += written
        print(f"Wrote {written} lab files to {lab_dir}")
    print(f"\nCompleted. Lab files written: {total}")


if __name__ == "__main__":
    main()
