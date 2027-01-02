"""Mood-conditioned music with MusicGen, re-ranked by our emotion classifier."""
import librosa
import numpy as np
import torch
from transformers import (ASTFeatureExtractor, ASTForAudioClassification,
                          AutoProcessor, MusicgenForConditionalGeneration)

from find_piano import OTHERS, TAGGER
from find_piano import SR as TAGGER_SR
from model import EmotionCNN
from preprocess import SR, log_mel

MODEL_ID = "facebook/musicgen-small"   # weights are CC-BY-NC 4.0
CLIP_SEC = 8              # same length as the clips in the piano evaluation
MAX_NEW_TOKENS = 403      # 50 tokens per second, plus 3 for MusicGen's delay pattern


def build_prompt(valence, arousal):
    """Turn a point on the valence-arousal plane (-1..1) into a piano prompt."""
    if arousal > 0.33:
        energy = "fast lively tempo, loud, busy rhythmic notes"
    elif arousal < -0.33:
        energy = "slow tempo, soft and gentle, sparse notes"
    else:
        energy = "moderate tempo, flowing notes"
    if valence > 0.33:
        mood = "bright, cheerful, major key"
    elif valence < -0.33:
        mood = "melancholic, minor key" if arousal <= 0.33 else "tense, dramatic, minor key"
    else:
        mood = "reflective mood"
    return f"solo piano recital, only one piano, {mood}, {energy}"


class MoodGenerator:
    def __init__(self, classifier_path="emotion_cnn.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.musicgen = MusicgenForConditionalGeneration.from_pretrained(MODEL_ID).to(self.device)
        self.sample_rate = self.musicgen.config.audio_encoder.sampling_rate
        saved = torch.load(classifier_path, map_location="cpu")
        self.mean, self.std = saved["mean"], saved["std"]
        self.classifier = EmotionCNN()
        self.classifier.load_state_dict(saved["model"])
        self.classifier.eval()
        self.extractor = ASTFeatureExtractor.from_pretrained(TAGGER)
        self.tagger = ASTForAudioClassification.from_pretrained(TAGGER).to(self.device).eval()
        self.tag_index = {name: i for i, name in self.tagger.config.id2label.items()}

    def piano_check(self, audio, min_piano=0.2, max_other=0.1):
        """Same test that selected the DEAM piano songs."""
        y = librosa.resample(audio, orig_sr=self.sample_rate, target_sr=TAGGER_SR)
        inputs = self.extractor(y, sampling_rate=TAGGER_SR, return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.tagger(**inputs).logits)[0]
        piano = probs[self.tag_index["Piano"]].item()
        other = max(probs[self.tag_index[name]].item() for name in OTHERS)
        return {"piano": piano, "other": other,
                "is_piano": piano >= min_piano and other <= max_other}

    def score(self, audio):
        """Return the classifier's (valence, arousal) for one clip."""
        y = librosa.resample(audio, orig_sr=self.sample_rate, target_sr=SR)
        x = torch.from_numpy(log_mel(y)).float()
        with torch.no_grad():
            return self.classifier(((x - self.mean) / self.std)[None])[0].tolist()

    def generate(self, valence, arousal, candidates=6):
        """Generate clips; piano ones come first, ordered by closeness to the target."""
        prompt = build_prompt(valence, arousal)
        inputs = self.processor(text=[prompt] * candidates, padding=True,
                                return_tensors="pt").to(self.device)
        out = self.musicgen.generate(**inputs, do_sample=True, guidance_scale=3,
                                     max_new_tokens=MAX_NEW_TOKENS)
        clips = []
        for i in range(candidates):
            audio = out[i, 0, :CLIP_SEC * self.sample_rate].cpu().numpy().astype(np.float32)
            audio = audio / max(1.0, float(np.abs(audio).max()))   # avoid clipping
            v, a = self.score(audio)
            clips.append({"audio": audio, "valence": v, "arousal": a, "index": i,
                          "distance": float(np.hypot(v - valence, a - arousal)),
                          **self.piano_check(audio)})
        # Passing clips rank by mood; failing ones follow, most piano-like first.
        clips.sort(key=lambda c: (not c["is_piano"],
                                  c["distance"] if c["is_piano"] else c["other"] - c["piano"]))
        return prompt, clips
