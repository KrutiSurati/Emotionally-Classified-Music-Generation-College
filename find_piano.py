"""Find piano-only songs in DEAM with a pretrained AudioSet tagger.

Usage: python find_piano.py --data /content/deam --labels labels.csv --out piano_songs.csv
"""
import argparse
from pathlib import Path

import librosa
import pandas as pd
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

TAGGER = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000                      # sample rate the tagger expects
STARTS = (0, 15, 30)            # three 10-second windows per song
OTHERS = ["Drum", "Drum kit", "Singing", "Speech", "Guitar", "Violin, fiddle",
          "Synthesizer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-piano", type=float, default=0.2)
    parser.add_argument("--max-other", type=float, default=0.1)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = ASTFeatureExtractor.from_pretrained(TAGGER)
    tagger = ASTForAudioClassification.from_pretrained(TAGGER).to(device).eval()
    index = {name: i for i, name in tagger.config.id2label.items()}

    # One row per song; keep the original split so test songs stay unseen.
    songs = pd.read_csv(args.labels).drop_duplicates("song_id")
    songs = songs[["song_id", "valence", "arousal", "split"]]
    audio = {int(p.stem): p for p in args.data.rglob("*.mp3") if p.stem.isdigit()}

    rows = []
    for n, row in enumerate(songs.itertuples(), 1):
        y, _ = librosa.load(audio[row.song_id], sr=SR, duration=45)
        windows = [y[s * SR:(s + 10) * SR] for s in STARTS]
        windows = [w for w in windows if len(w) >= 5 * SR]
        inputs = extractor(windows, sampling_rate=SR, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.sigmoid(tagger(**inputs).logits).mean(0)
        rows.append({"song_id": row.song_id,
                     "piano": probs[index["Piano"]].item(),
                     "other": max(probs[index[name]].item() for name in OTHERS),
                     "valence": row.valence, "arousal": row.arousal,
                     "split": row.split})
        if n % 100 == 0:
            print(f"{n}/{len(songs)} songs checked", flush=True)

    table = pd.DataFrame(rows)
    table["selected"] = (table.piano >= args.min_piano) & (table.other <= args.max_other)
    table.to_csv(args.out, index=False)
    print("Piano songs found:", int(table.selected.sum()))
    print(table[table.selected].split.value_counts().to_string())


if __name__ == "__main__":
    main()
