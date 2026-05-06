import argparse, csv, json, os, unicodedata
import torch
import torchaudio
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
from tqdm import tqdm
def load_ipa_table(tsv_path: str) -> dict:
    """Returns {(word, lang): ipa_string} from headerless TSV."""
    table = {}
    with open(tsv_path, encoding="utf-8") as f:
        # csv.reader with tab delimiter handles the 3-column format: word, lang, ipa
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3:
                continue
            word, lang, ipa = (c.strip() for c in row[:3])
            # Normalize key to match the extracted segment text
            norm_word = unicodedata.normalize('NFC', word)
            table[(norm_word, lang)] = ipa
    return table

def attach_ipa(segments: list, table: dict) -> list:
    enriched_segments = []
    missing_count = 0
    
    for s in segments:
        # Get standardized IPA from our bridge table
        ipa_val = table.get((s["text"], s["lang"]), "")
        if not ipa_val:
            missing_count += 1
            continue # Skip segments with no standardized ground truth
            
        s["ipa"] = ipa_val
        enriched_segments.append(s)
        
    print(f"ℹ  Standardized {len(enriched_segments)} segments. (Dropped {missing_count} missing matches)")
    return enriched_segments

_MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"


    

def load_xlsr(device: str):
    print(f"  Loading {_MODEL_NAME} …")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(_MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(_MODEL_NAME).to(device)
    model.eval()
    print("  Model ready.\n")
    return feature_extractor, model


def embed_audio(audio_path, feature_extractor, model, device, target_sr=16_000):
    waveform, sr = sf.read(audio_path, dtype="float32")
    
    # stereo → mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    
    # resample if needed
    if sr != target_sr:
        import resampy
        waveform = resampy.resample(waveform, sr, target_sr)

    inputs = feature_extractor(
        waveform,
        return_tensors="pt",
        sampling_rate=target_sr,
    ).input_values.to(device)

    with torch.no_grad():
        hidden = model(inputs).last_hidden_state

    return hidden.mean(dim=1).squeeze().cpu()

















def build_dataset(manifest_paths: list, ipa_tsv: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Merge Manifests
    raw_segments = []
    for mp in manifest_paths:
        with open(mp, encoding="utf-8") as f:
            raw_segments.extend(json.load(f))

    # 2. Harmonize IPA (The "Shared Space" Bridge)
    ipa_table = load_ipa_table(ipa_tsv)
    segments = attach_ipa(raw_segments, ipa_table)

    # 3. Generate Embeddings
    feature_extractor, model = load_xlsr(device)
    embeddings = {}

    for seg in tqdm(segments, desc="Generating XLSR Embeddings"):
        ap = seg["audio_path"]
        if os.path.isfile(ap):
            key = os.path.basename(ap)
            embeddings[key] = embed_audio(ap, feature_extractor, model, device)
            seg["embedding_key"] = key

    # 4. Save Final Dataset
    with open(os.path.join(out_dir, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)
    torch.save(embeddings, os.path.join(out_dir, "embeddings.pt"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--ipa-table", required=True)
    p.add_argument("--outdir", default="data")
    args = p.parse_args()
    build_dataset(args.manifests, args.ipa_table, args.outdir)