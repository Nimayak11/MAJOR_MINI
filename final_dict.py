import os
import unicodedata
from pathlib import Path

HINDI_LABS = Path(r"c:/Users/Navya/Documents/8th sem/code/Major_31/data/raw/hindi.wav")
URDU_LABS = Path(r"c:/Users/Navya/Documents/8th sem/code/Major_31/data/raw/urdu.wav")

def create_g2g_from_labs(lab_dir, output_file):
    word_dict = {}
    files = list(lab_dir.glob("*.lab"))
    total = len(files)
    
    print(f"Processing {total} files from {lab_dir.name}...")
    
    for idx, lab_path in enumerate(files):
        try:
            with open(lab_path, 'r', encoding='utf-8') as f:
                # Normalize to NFC to ensure characters like 'آ' are single units
                sentence = unicodedata.normalize('NFC', f.read().strip())
                words = sentence.split()
                
                for word in words:
                    # G2G mapping: "word" -> "w o r d"
                    graphemes = " ".join([char for char in word])
                    word_dict[word] = graphemes
            
            if idx % 500 == 0:
                print(f"  Progress: {idx}/{total} files...")
                
        except Exception as e:
            print(f"Error reading {lab_path.name}: {e}")

    with open(output_file, 'w', encoding='utf-8') as f:
        for word in sorted(word_dict.keys()):
            f.write(f"{word}\t{word_dict[word]}\n")
    
    print(f" Generated {output_file} with {len(word_dict)} unique words.")

if __name__ == "__main__":
    # Process Hindi
    if HINDI_LABS.exists():
        create_g2g_from_labs(HINDI_LABS, "hindi_final_g2g.txt")
    else:
        print("Hindi path not found!")

    # Process Urdu
    if URDU_LABS.exists():
        create_g2g_from_labs(URDU_LABS, "urdu_final_g2g.txt")
    else:
        print("Urdu path not found!")