"""Listen to Ifa's voice with and without Chatterbox Turbo's tags, to judge them by ear. Run on the PC.

    python scripts/try_voice.py                       # a set of moods, each plain / with its sound / with its style
    python scripts/try_voice.py "Oh no, that failed." # your sentence with every sound and style tag in turn

Stop Ifa first (the voice model is loaded here too). Clips are played in order and saved in voice_try/.
Everything stays on this PC.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ifa.core import moods
from ifa.utils.devices import resolve_device

OUT = Path("voice_try")

MOOD_LINES = [
    ("sad", "Oh no, that didn't work."),
    ("happy", "I found it, it's right here!"),
    ("annoyed", "Fine, I'll do it again."),
    ("tired", "It's been a long day."),
    ("excited", "We actually did it!"),
    ("angry", "I told you not to touch that."),
]


def variants(args: list[str]) -> list[tuple[str, str]]:
    if args:
        text = " ".join(args)
        return (
            [("plain", text)]
            + [(f"sound {s}", f"[{s}] {text}") for s in moods.SOUNDS]
            + [(f"style {s}", f"[{s}] {text}") for s in moods.STYLES]
        )
    result = []
    for mood, text in MOOD_LINES:
        result.append((f"{mood}: plain", text))
        if mood in moods.MOOD_SOUND:
            result.append((f"{mood}: sound [{moods.MOOD_SOUND[mood]}]", f"[{moods.MOOD_SOUND[mood]}] {text}"))
        if mood in moods.MOOD_STYLE:
            result.append((f"{mood}: style [{moods.MOOD_STYLE[mood]}]", f"[{moods.MOOD_STYLE[mood]}] {text}"))
    return result


def main() -> None:
    import sounddevice as sd
    import torchaudio
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    device = resolve_device("IFA_TTS_DEVICE", auto_mps=False)
    voice = os.environ.get("IFA_VOICE_SAMPLE", "ifa/audios/voice.wav")
    print(f"Loading Chatterbox Turbo on {device}...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    OUT.mkdir(exist_ok=True)

    for number, (label, text) in enumerate(variants(sys.argv[1:]), start=1):
        print(f"\n[{number}] {label}\n    {text}")
        wav = model.generate(text, audio_prompt_path=voice)
        name = re.sub(r"[^a-z0-9]+", "_", f"{number:02d}_{label}".lower()).strip("_")
        torchaudio.save(str(OUT / f"{name}.wav"), wav.detach().cpu(), model.sr)
        sd.play(wav.squeeze().detach().cpu().numpy(), model.sr)
        sd.wait()
        time.sleep(0.6)
    print(f"\nSaved in {OUT.resolve()}")


if __name__ == "__main__":
    main()
