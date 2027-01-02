"""Gradio demo. Run: python app.py"""
import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.figure import Figure

from generator import MoodGenerator

generator = MoodGenerator()

PRESETS = {"😊 Happy": (0.6, 0.6), "😌 Calm": (0.6, -0.6),
           "😢 Sad": (-0.6, -0.6), "😠 Tense": (-0.6, 0.6)}
QUADRANTS = [(0, 0, "Happy", "#fff1c2"), (0, -1, "Calm", "#d7f2df"),
             (-1, -1, "Sad", "#dbe7fb"), (-1, 0, "Tense", "#fbdcd9")]


def mood_map(valence, arousal, clips):
    fig = Figure(figsize=(5, 5))
    ax = fig.subplots()
    for x, y, name, colour in QUADRANTS:
        ax.add_patch(matplotlib.patches.Rectangle((x, y), 1, 1, color=colour))
        ax.text(x + 0.5, y + (0.93 if y == 0 else 0.07), name, ha="center",
                va="center", fontsize=12, color="#555")
    ax.scatter(valence, arousal, marker="*", s=350, color="black", label="Your target", zorder=3)
    for n, clip in enumerate(clips, 1):
        ax.scatter(clip["valence"], clip["arousal"], s=260 if n == 1 else 180,
                   color="#6d28d9" if n == 1 else "#9ca3af", zorder=4, alpha=0.9)
        ax.text(clip["valence"], clip["arousal"], str(n), color="white", ha="center",
                va="center", fontweight="bold", zorder=5)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal",
           xlabel="Valence (sad → happy)", ylabel="Arousal (calm → energetic)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False)
    fig.tight_layout()
    return fig


def make_music(valence, arousal, progress=gr.Progress()):
    progress(0.1, desc="Composing six clips and keeping the best piano ones...")
    prompt, clips = generator.generate(valence, arousal)
    players = [(generator.sample_rate, (c["audio"] * 32767).astype(np.int16)) for c in clips[:3]]
    table = [[n, round(c["valence"], 2), round(c["arousal"], 2), round(c["distance"], 2),
              "yes" if c["is_piano"] else "no"]
             for n, c in enumerate(clips[:3], 1)]
    if not clips[0]["is_piano"]:
        gr.Warning("No clip passed the piano check. Please generate again.")
    return (*players, mood_map(valence, arousal, clips[:3]), prompt, table)


with gr.Blocks(title="Mood Piano") as demo:
    gr.Markdown("# 🎹 Mood Piano\nChoose a mood and get an 8-second piano clip. "
                "Six clips are composed; the best three piano clips are shown.")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. Pick a mood")
            with gr.Row():
                buttons = {name: gr.Button(name, min_width=110) for name in PRESETS}
            valence = gr.Slider(-1, 1, value=0.6, step=0.1, label="Valence (sad → happy)")
            arousal = gr.Slider(-1, 1, value=0.6, step=0.1, label="Arousal (calm → energetic)")
            go = gr.Button("Generate music", variant="primary", size="lg")
            gr.Markdown("### 2. Listen")
            best = gr.Audio(label="① Classifier's pick")
            second = gr.Audio(label="② Runner-up")
            third = gr.Audio(label="③ Third")
        with gr.Column():
            gr.Markdown("### Mood map")
            plot = gr.Plot(show_label=False)
            gr.Markdown("The star is your target. Numbered dots show where the "
                        "classifier places each clip. It can be wrong, so trust your ears too.")
            with gr.Accordion("Details", open=False):
                prompt = gr.Textbox(label="Prompt sent to MusicGen")
                table = gr.Dataframe(headers=["clip", "valence", "arousal", "distance", "piano?"])
    with gr.Accordion("How it works", open=False):
        gr.Markdown("1. Your mood becomes a text prompt.\n2. Pretrained MusicGen-small "
                    "composes six clips.\n3. An audio tagger checks which ones are piano.\n"
                    "4. A CNN trained on the DEAM dataset estimates each clip's mood.\n"
                    "5. Piano clips are ranked by closeness to your target.")

    for name, button in buttons.items():
        button.click(lambda name=name: PRESETS[name], outputs=[valence, arousal])
    go.click(make_music, [valence, arousal], [best, second, third, plot, prompt, table])

if __name__ == "__main__":
    demo.launch(share=True, theme=gr.themes.Soft(primary_hue="violet"))
