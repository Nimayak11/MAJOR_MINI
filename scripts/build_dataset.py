"""
build_dataset.py

Merges Hindi + Urdu manifests, attaches IPA from a lookup table, generates
wav2vec2-XLSR embeddings, and saves:

    data/dataset.json     ← enriched metadata for every segment
    data/embeddings.pt    ← {filename: tensor(1024,)} dict

IPA lookup table (data/ipa_lookup.tsv) — tab-separated, no header:
    किताब   hi   kɪˈtaːb
    کتاب    ur   kɪˈtaːb
    پانی    ur   ˈpaːniː
    पानी    hi   ˈpaːniː

Usage:
    python build_dataset.py \
        --manifests data/segments/hindi/manifest.json \
                    data/segments/urdu/manifest.json \
        --ipa-table data/ipa_lookup.tsv \
        --outdir    data

Requirements:
    pip install transformers torchaudio torch tqdm
"""

import argparse
import csv
import json
import os
import numpy as np
import soundfile as sf

import torch
import torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Processor, Wav2Vec2Model
from tqdm import tqdm

\
\
\


def load_ipa_table(tsv_path: str) -> dict:
    """Returns {(word, lang): ipa_string}."""
    table = {}
    with open(tsv_path, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 3:
                continue
            word, lang, ipa = (c.strip() for c in row[:3])
            table[(word, lang)] = ipa
    return table


def attach_ipa(segments: list, table: dict) -> list:
    missing = sum(
        1 for s in segments
        if not table.get((s["text"], s["lang"]))
    )
    for s in segments:
        s["ipa"] = table.get((s["text"], s["lang"]), "")
    if missing:
        print(f"  {missing}/{len(segments)} segments have no IPA — "
              "they will be excluded from contrastive training.")
    return segments



_MODEL_NAME = "facebook/wav2vec2-large-xlsr-53"


\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
    
\
\
\

def load_xlsr(device: str):
    print(f"  Loading {_MODEL_NAME} …")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(_MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(_MODEL_NAME).to(device)
    model.eval()
    print("  Model ready.\n")
    return feature_extractor, model


def embed_audio(audio_path, feature_extractor, model, device, target_sr=16_000):
    waveform, sr = sf.read(audio_path, dtype="float32")
    
    \
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    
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
    print(f"  Device: {device}\n")

    segments = []
    for mp in manifest_paths:
        with open(mp, encoding="utf-8") as f:
            batch = json.load(f)
        print(f"   {len(batch):4d} segments  ←  {mp}")
        segments.extend(batch)
    print(f"   ")
    print(f"   {len(segments):4d} total segments\n")

    ipa_table = load_ipa_table(ipa_tsv)
    segments  = attach_ipa(segments, ipa_table)

    processor, model = load_xlsr(device)
    embeddings: dict[str, torch.Tensor] = {}

    for seg in tqdm(segments, desc="Embedding"):
        ap = seg["audio_path"]
        if not os.path.isfile(ap):
            print(f"  Missing: {ap}")
            seg["embedding_key"] = None
            continue
        key = os.path.basename(ap)
        embeddings[key] = embed_audio(ap, processor, model, device)
        seg["embedding_key"] = key

    dataset_path    = os.path.join(out_dir, "dataset.json")
    embeddings_path = os.path.join(out_dir, "embeddings.pt")

    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)

    torch.save(embeddings, embeddings_path)

    print(f"\n  dataset.json    →  {dataset_path}")
    print(f"  embeddings.pt   →  {embeddings_path}")
    print(f"    {len(segments)} records  |  {len(embeddings)} embeddings\n")



if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build dataset with XLSR embeddings.")
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--ipa-table", required=True)
    p.add_argument("--outdir",    default="data")
    args = p.parse_args()

    build_dataset(
        manifest_paths = args.manifests,
        ipa_tsv        = args.ipa_table,
        out_dir        = args.outdir,
    )
