# Cross-Lingual Phonetic Embeddings for Hindi and Urdu

This project implements a contrastive learning approach to learn phonetic embeddings that capture phonological similarities between Hindi and Urdu speech segments.

## Overview

The project uses wav2vec2 XLSR embeddings as input and trains a projection head to learn a shared phonetic space where similar phonemes from both languages are closer together, regardless of their acoustic realization differences.

## Key Components

- **Data Processing**: Extracts speech segments from Hindi and Urdu audio datasets
- **Embedding Extraction**: Uses facebook/wav2vec2-large-xlsr-53 for acoustic feature extraction
- **Contrastive Training**: Trains a projection head using symmetric InfoNCE loss
- **Evaluation**: Assesses phonetic alignment through cosine similarity and clustering metrics

## Scripts

- `scripts/build_dataset.py`: Processes audio data and extracts embeddings
- `scripts/train.py`: Trains the projection model
- `scripts/evaluate.py`: Evaluates model performance with various metrics
- `scripts/interpretability_analysis.py`: Analyzes learned representations

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare data:
```bash
python scripts/build_dataset.py --manifests data/segments/hindi/manifest.json data/segments/urdu/manifest.json --ipa-table data/ipa_lookup.tsv --outdir data
```

3. Train model:
```bash
python scripts/train.py --dataset data/dataset.json --embeddings data/embeddings.pt --outdir checkpoints
```

4. Evaluate:
```bash
python scripts/evaluate.py --dataset data/dataset.json --embeddings data/embeddings.pt --checkpoint checkpoints/best_model.pt --outdir results
```

## Data

The project uses speech data from:
- Hindi: Common Voice Hindi dataset
- Urdu: Common Voice Urdu dataset

IPA transcriptions are generated using epitran for phonological analysis.

## Citation

If you use this code, please cite:

```
@misc{crosslingual-phonetic-embeddings,
  title={Cross-Lingual Phonetic Embeddings for Hindi and Urdu},
  author={Your Name},
  year={2024}
}
```

## License

MIT License