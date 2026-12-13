"""The mood tags Ifa puts in her replies, for the avatar.

The model starts a reply, or a sentence where her mood changes, with a tag like `[annoyed]`. The tag is never
spoken or shown: it sets the mood the avatar acts in (face, posture, which animation plays) while she says
what follows. Any other single word in square brackets is dropped from speech too, so a made-up tag such as
`[sigh]` is never read aloud.
"""
from __future__ import annotations

import re

MOODS = ("neutral", "happy", "excited", "sad", "annoyed", "angry", "curious", "tired")
TAG = re.compile(r"\[([A-Za-z]{2,16})\]")


def framing() -> str:
    """The part of the system prompt that teaches the model to tag its replies."""
    names = " ".join(f"[{mood}]" for mood in MOODS)
    return (
        f"Mood tags: begin every reply with one mood tag in square brackets, from: {names}. It sets how your face and "
        "body act while you say it, and is never spoken. Use [neutral] for plain answers and pick another mood only when "
        "it really fits what you are saying. If your mood changes mid-reply, put the new tag before that sentence. "
        "Never write any other word in square brackets."
    )


def split(text: str) -> list[tuple[str | None, str]]:
    """Cut `text` at its tags: [(mood, words)], tags removed.

    `mood` is None when nothing changed (text before any tag, or after a tag that isn't a mood). A tag with no
    words after it gives (mood, "") so the change still counts.
    """
    pieces = TAG.split(text)  # text, tag, text, tag, text ...
    result: list[tuple[str | None, str]] = []
    first = pieces[0].strip()
    if first:
        result.append((None, first))
    for tag, words in zip(pieces[1::2], pieces[2::2]):
        mood = tag.lower() if tag.lower() in MOODS else None
        words = words.strip()
        if mood or words:
            result.append((mood, words))
    return result


def plain(text: str) -> str:
    """`text` without its tags, for checks that read the words."""
    return " ".join(words for _, words in split(text) if words)
