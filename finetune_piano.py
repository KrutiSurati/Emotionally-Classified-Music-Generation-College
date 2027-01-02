"""Fine-tune the emotion classifier on 8-second piano clips from DEAM.

Usage: python finetune_piano.py --data /content/deam --songs piano_songs.csv \
           --base emotion_cnn.pt --out emotion_cnn_piano.pt
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch import nn

from model import EmotionCNN
from preprocess import SR, log_mel

CLIP_SEC = 8        # same length as the generated clips
HOP_SEC = 4         # neighbouring clips overlap by half
MAX_SEC = 45
NAMES = ["valence", "arousal"]


def load_clips(songs, data_dir):
    audio = {int(p.stem): p for p in data_dir.rglob("*.mp3") if p.stem.isdigit()}
    specs, rows = [], []
    for song in songs.itertuples():
        y, _ = librosa.load(audio[song.song_id], sr=SR, duration=MAX_SEC)
        for start in range(0, len(y) - CLIP_SEC * SR + 1, HOP_SEC * SR):
            specs.append(log_mel(y[start:start + CLIP_SEC * SR]))
            rows.append((song.song_id, song.split, song.valence, song.arousal))
    meta = pd.DataFrame(rows, columns=["song_id", "split"] + NAMES)
    return torch.from_numpy(np.stack(specs)).float(), meta


def song_scores(model, x, meta):
    """Average the clip predictions for each song."""
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[i:i + 64]) for i in range(0, len(x), 64)])
    frame = meta[["song_id"] + NAMES].copy()
    frame["pred_valence"], frame["pred_arousal"] = pred.cpu().numpy().T
    return frame.groupby("song_id").mean()


def mae(table, name):
    return (table[f"pred_{name}"] - table[name]).abs().mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--songs", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    songs = pd.read_csv(args.songs)
    songs = songs[songs.selected]
    print(f"{len(songs)} piano songs. Songs per mood in the training set:")
    train_songs = songs[songs.split == "train"]
    for v_name, v in [("happy", train_songs.valence >= 0), ("sad", train_songs.valence < 0)]:
        for a_name, a in [("energetic", train_songs.arousal >= 0), ("calm", train_songs.arousal < 0)]:
            print(f"  {v_name}, {a_name}: {(v & a).sum()}")

    x, meta = load_clips(songs, args.data)
    saved = torch.load(args.base, map_location="cpu")
    mean, std = saved["mean"], saved["std"]
    x = ((x - mean) / std).to(device)
    part = {s: np.flatnonzero(meta.split == s) for s in ["train", "val", "test"]}
    sets = {s: (x[torch.from_numpy(i).to(device)], meta.iloc[i]) for s, i in part.items()}
    print({s: len(i) for s, i in part.items()}, "clips")

    model = EmotionCNN().to(device)
    model.load_state_dict(saved["model"])
    before = song_scores(model, *sets["test"])

    train_x, train_meta = sets["train"]
    train_y = torch.tensor(train_meta[NAMES].to_numpy(), dtype=torch.float32).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    def val_loss():
        t = song_scores(model, *sets["val"])
        return np.mean([((t[f"pred_{n}"] - t[n]) ** 2).mean() for n in NAMES])

    # Epoch 0 is the untouched model, so we only keep changes that help validation.
    best, waited = val_loss(), 0
    torch.save({"model": model.state_dict(), "mean": mean, "std": std}, args.out)
    print(f"epoch  0  val {best:.4f}")
    for epoch in range(1, 31):
        model.train()
        for batch in torch.randperm(len(train_x)).split(32):
            if len(batch) < 2:
                continue
            batch = batch.to(device)
            loss = nn.functional.mse_loss(model(train_x[batch]), train_y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        val = val_loss()
        print(f"epoch {epoch:2d}  val {val:.4f}", flush=True)
        if val < best:
            best, waited = val, 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std}, args.out)
        else:
            waited += 1
            if waited == 6:
                break

    model.load_state_dict(torch.load(args.out, map_location=device)["model"])
    after = song_scores(model, *sets["test"])
    print(f"\nPiano test set: {len(after)} songs (MAE, lower is better)")
    for name in NAMES:
        guess = (train_songs[name].mean() - after[name]).abs().mean()
        print(f"{name}: before {mae(before, name):.3f}  after {mae(after, name):.3f}"
              f"  predict-the-mean {guess:.3f}")


if __name__ == "__main__":
    main()
