\
import os, json
import parselmouth
from tqdm import tqdm
import tgt

def extract_from_folder(wav_dir, textgrid_dir, output_dir, lang, tier_name="words", min_duration=0.05):
    os.makedirs(output_dir, exist_ok=True)
    all_segments = []

    tg_files = [f for f in os.listdir(textgrid_dir) if f.endswith(".TextGrid")]

    for tg_fname in tqdm(tg_files, desc=f"[{lang}]"):
        stem     = os.path.splitext(tg_fname)[0]
        wav_path = os.path.join(wav_dir, stem + ".wav")
        tg_path  = os.path.join(textgrid_dir, tg_fname)

        if not os.path.isfile(wav_path):
            print(f"  No matching .wav for {tg_fname}, skipping")
            continue

        try:
            snd = parselmouth.Sound(wav_path)
            tg  = tgt.read_textgrid(tg_path)

            if tier_name not in [t.name for t in tg.tiers]:
                print(f"  No '{tier_name}' tier in {tg_fname}, skipping")
                continue

            tier = tg.get_tier_by_name(tier_name)

            for interval in tier.intervals:
                label    = interval.text.strip()
                start    = interval.start_time
                end      = interval.end_time
                duration = end - start

                if label in ("", "sp", "sil", "spn", "<unk>") or duration < min_duration:
                    continue

                seg_snd  = snd.extract_part(from_time=start, to_time=end, preserve_times=False)
                fname    = f"{lang}_{stem}_seg{interval.start_time:.3f}_{label}.wav"
                out_path = os.path.join(output_dir, fname)
                seg_snd.save(out_path, "WAV")

                all_segments.append({
                    "audio_path":    os.path.abspath(out_path),
                    "text":          label,
                    "lang":          lang,
                    "source_file":   stem,
                    "start":         round(start, 4),
                    "end":           round(end, 4),
                    "duration":      round(duration, 4),
                    "ipa":           "",
                    "embedding_key": None,
                })

        except Exception as e:
            print(f"  Error processing {tg_fname}: {e}")


    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(all_segments, f, ensure_ascii=False, indent=2)

    print(f"\n  [{lang}] {len(all_segments)} segments → {output_dir}")
    return all_segments

extract_from_folder(
    wav_dir      = "data/raw/hindi.wav",
    textgrid_dir = "data/raw/hindi.TextGrid",
    output_dir   = "data/segments/hindi",
    lang         = "hi",
)

extract_from_folder(
    wav_dir      = "data/raw/urdu.wav",
    textgrid_dir = "data/raw/urdu.TextGrid",
    output_dir   = "data/segments/urdu",
    lang         = "ur",
)