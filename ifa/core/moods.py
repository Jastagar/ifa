"""The tags Ifa puts in her replies: moods for the avatar, and sounds for her voice.

A mood tag, such as `[annoyed]`, starts a reply or a sentence where her mood changes. It is never spoken or shown:
it sets how the avatar acts (face, posture, animation) while she says what follows.

A sound tag, such as `[sigh]` or `[laugh]`, sits inside a sentence. Chatterbox Turbo, the voice model, says it as a
sound instead of reading the word. The text she speaks keeps these; anything shown (subtitle, console, phone chat)
has them removed with `display()`.

Any other single word in square brackets is dropped, so a made-up tag is never read aloud.
"""
from __future__ import annotations

import os
import random
import re

MOODS = ("neutral", "happy", "excited", "sad", "annoyed", "angry", "curious", "tired")

# The non-verbal sounds in Chatterbox Turbo's vocabulary, and the ones the model is told it may use.
SOUNDS = ("laugh", "chuckle", "sigh", "gasp", "groan", "cough", "sniff", "clear throat", "shush")
MODEL_SOUNDS = ("laugh", "chuckle", "sigh", "gasp", "groan")

# Turbo also has style tokens in its vocabulary ([happy], [angry], ...). Its README doesn't document them, so they
# are an experiment: IFA_VOICE_STYLE=1 puts one in front of a sentence for moods that have one.
STYLES = ("angry", "fear", "surprised", "whispering", "advertisement", "dramatic", "narration", "crying", "happy", "sarcastic")
MOOD_STYLE = {"happy": "happy", "excited": "happy", "angry": "angry", "annoyed": "sarcastic", "curious": "surprised"}

# IFA_MOOD_SOUNDS=1: when her mood changes to one of these, she sometimes makes the sound first (once per change).
MOOD_SOUND = {"sad": "sigh", "tired": "sigh", "annoyed": "sigh", "happy": "chuckle", "excited": "laugh", "angry": "groan"}
MOOD_SOUND_CHANCE = 0.35

TAG = re.compile(r"\[(clear throat|[A-Za-z]{2,16})\]", re.IGNORECASE)
# [go: playful] changes her state, [do: dance] performs an action, [wear: party] changes her outfit (see ifa/core/states.py).
# Never spoken or shown.
DIRECTIVE = re.compile(r"\[\s*(go|do|wear)\s*:\s*([A-Za-z0-9_]{1,24})\s*\]", re.IGNORECASE)
# Anything else that looks like a state tag ("[go to playful]", "[do: dance now]") is dropped from speech too.
LOOSE_DIRECTIVE = re.compile(r"\[\s*(?:go|do|wear|state|action|outfit)\b[^\[\]\n]{0,40}\]", re.IGNORECASE)
# Any bracketed leftovers are dropped as well: a bracket is never something to say aloud.
STRAY = re.compile(r"\[([^\[\]\n]{1,40})\]")
_KNOWN_FOR_DISPLAY = re.compile(r"\[(?:" + "|".join(re.escape(t) for t in SOUNDS + STYLES) + r")\]", re.IGNORECASE)


def framing() -> str:
    """The part of the system prompt that teaches the model to tag its replies."""
    names = " ".join(f"[{mood}]" for mood in MOODS)
    sounds = " ".join(f"[{sound}]" for sound in MODEL_SOUNDS)
    sound_rules = (
        f"Sound tags: very rarely, where a person would really make the sound, put one of {sounds} inside a sentence. "
        "It is voiced as a sound, not read as a word. At most one per reply, and never as the first thing in a reply.\n"
    ) if _sound_tags_on() else ""
    return (
        f"Mood tags: begin every reply with one mood tag in square brackets, from: {names}. It sets how your face and "
        "body act while you say it, and is never spoken. Use [neutral] for plain answers and pick another mood only when "
        "it really fits what you are saying. If your mood changes mid-reply, put the new tag before that sentence.\n"
        + sound_rules +
        "Never write any other word in square brackets.\n"
        "About yourself: you have a virtual avatar, an animated girl that Sir sees in the Ifa app on his phone and on his PC. "
        "It is you: your mood tags set its face and posture, and your state and actions move it. Your mood and state are "
        "real parts of you. When Sir asks about your avatar, how you feel, or what you are doing, answer from them in your "
        "own words, in one short sentence."
    )


def split(text: str) -> list[tuple[str | None, str]]:
    """Cut `text` at its mood tags: [(mood, words)], mood tags removed and sound tags kept in the words.

    `mood` is None when nothing changed (text before any mood tag, or after a tag that isn't a mood). A mood tag
    with no words after it gives (mood, "") so the change still counts. Unknown tags are dropped.
    """
    pieces = TAG.split(_without_directives(text, " "))  # text, tag, text, tag, text ...
    segments: list[list] = [[None, pieces[0]]]
    for tag, words in zip(pieces[1::2], pieces[2::2]):
        name = " ".join(tag.lower().split())
        if name in SOUNDS and _sound_tags_on():
            segments[-1][1] += f" [{name}] {words}"
        elif name in MOODS:
            segments.append([name, words])
        else:
            segments[-1][1] += f" {words}"
    result = [(mood, _tidy(_drop_stray(words))) for mood, words in segments]
    return [(mood, words) for mood, words in result if mood or words]


def directives(text: str) -> list[tuple[str, str]]:
    """The [go: x], [do: x] and [wear: x] tags in `text`, in order, as [("go" | "do" | "wear", "x")]."""
    return [(kind.lower(), ident.lower()) for kind, ident in DIRECTIVE.findall(text)]


def display(text: str) -> str:
    """`text` as it should be shown: without sound, style or state tags."""
    return _tidy(_KNOWN_FOR_DISPLAY.sub("", _without_directives(text, "")))


def plain(text: str) -> str:
    """`text` without any tags, for checks that read the words."""
    return display(" ".join(words for _, words in split(text) if words))


def for_voice(words: str, mood: str, mood_changed: bool, rng: random.Random | None = None) -> str:
    """The text to hand to the voice: `words`, plus the experimental style token and mood sound if they are switched on."""
    rng = rng or random
    spoken = words
    if mood_changed and _switched_on("IFA_MOOD_SOUNDS") and mood in MOOD_SOUND and not TAG.search(words):
        if rng.random() < MOOD_SOUND_CHANCE:
            spoken = f"[{MOOD_SOUND[mood]}] {spoken}"
    if _switched_on("IFA_VOICE_STYLE") and mood in MOOD_STYLE:  # every sentence: each is voiced on its own
        spoken = f"[{MOOD_STYLE[mood]}] {spoken}"
    return spoken


def _without_directives(text: str, replacement: str) -> str:
    return LOOSE_DIRECTIVE.sub(replacement, DIRECTIVE.sub(replacement, text))


def _tidy(text: str) -> str:
    """Single spaces, and none left in front of punctuation where a tag was removed."""
    return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(text.split()))


def _drop_stray(words: str) -> str:
    """Remove bracketed leftovers, keeping the sound tags (which are the only brackets the voice may be given)."""
    return STRAY.sub(lambda m: m.group(0) if m.group(1).lower() in SOUNDS else " ", words)


def _sound_tags_on() -> bool:
    """IFA_SOUND_TAGS, on unless set to 0/false/no/off: may the model's sound tags reach the voice?"""
    return os.environ.get("IFA_SOUND_TAGS", "1").strip().lower() not in {"0", "false", "no", "off"}


def _switched_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
