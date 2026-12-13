"""Which animation plays when, for the avatar. Edited in the launcher's Animations tab.

The page (launcher/static/avatar/avatar.html) reads `aikeya/animation-map.json`: for each slot, the clips to
pick from (at random) and an optional face expression to hold while the slot is active. Without the file she
behaves as before: the five idle clips, and the talking loop while she speaks.

The file sits next to the animations in the gitignored `aikeya/` folder, so it stays out of the repo. The
phone app reads the same file name from its own bundled copy of that folder.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from launcher import avatar_assets

PLAYABLE = {".vrma", ".bvh"}  # what the page can play today (.bvh is retargeted on load)
LISTED = PLAYABLE | {".fbx"}  # shown, so people know why a file isn't offered
MAX_CLIPS_PER_SLOT = 20
EXPRESSION = re.compile(r"^[A-Za-z0-9_]{0,32}$")

# Slots are what the page asks for: a state of Ifa's, or (while she speaks) a mood.
SLOTS = [
    {"id": "idle", "group": "state", "label": "Idle", "hint": "Waiting. One clip is picked at random, and she changes every loop or two."},
    {"id": "listening", "group": "state", "label": "Listening", "hint": "You're talking to her. Empty keeps the idle clips."},
    {"id": "thinking", "group": "state", "label": "Thinking", "hint": "Working on a reply. Empty keeps the idle clips."},
    {"id": "talking", "group": "state", "label": "Talking", "hint": "Speaking, when no mood below applies. Empty keeps her idle while she talks."},
    {"id": "happy", "group": "mood", "label": "Happy", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "excited", "group": "mood", "label": "Excited", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "sad", "group": "mood", "label": "Sad", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "annoyed", "group": "mood", "label": "Annoyed", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "angry", "group": "mood", "label": "Angry", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "curious", "group": "mood", "label": "Curious", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
    {"id": "tired", "group": "mood", "label": "Tired", "hint": "While she speaks in this mood. Her face and posture change even with no animations."},
]
SLOT_IDS = {slot["id"] for slot in SLOTS}

# Must match DEFAULT_MAP in avatar.html: what she does with no map file.
DEFAULTS = {
    "idle": {"clips": ["idle.vrma", "idle_2.vrma", "idle_3.vrma", "idle_4.vrma", "idle_5.vrma"], "expression": ""},
    "talking": {"clips": ["talking.vrma"], "expression": ""},
    "happy": {"clips": [], "expression": "happy"}, "excited": {"clips": [], "expression": "happy"},
    "sad": {"clips": [], "expression": "sad"}, "annoyed": {"clips": [], "expression": "angry"},
    "angry": {"clips": [], "expression": "angry"}, "curious": {"clips": [], "expression": "surprised"},
    "tired": {"clips": [], "expression": "relaxed"},
}


def _animations_dir() -> Path:
    return avatar_assets.DIR / "animations"


def _map_path() -> Path:
    return avatar_assets.DIR / "animation-map.json"


def list_files() -> list[dict]:
    folder = _animations_dir()
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in LISTED]
    return [{"name": p.name, "size": p.stat().st_size, "playable": p.suffix.lower() in PLAYABLE}
            for p in sorted(files, key=lambda p: p.name.lower())]


def _slot(clips: list[str], expression: str = "") -> dict:
    return {"clips": clips, "expression": expression}


def load() -> dict:
    """The saved map, with a slot for every id. A slot that was never saved gets the default behaviour."""
    saved: dict = {}
    try:
        data = json.loads(_map_path().read_text(encoding="utf-8"))
        if isinstance(data.get("slots"), dict):
            saved = data["slots"]
    except (OSError, ValueError, AttributeError):
        pass
    result = {}
    for slot in SLOTS:
        sid = slot["id"]
        entry = saved.get(sid)
        if isinstance(entry, dict):
            clips = [c for c in entry.get("clips", []) if isinstance(c, str)]
            expression = entry.get("expression", "")
            result[sid] = _slot(clips, expression if isinstance(expression, str) else "")
        else:
            default = DEFAULTS.get(sid)
            result[sid] = _slot(list(default["clips"]), default["expression"]) if default else _slot([])
    return result


def validate(slots: object) -> dict:
    if not isinstance(slots, dict):
        raise ValueError("the map must be an object of slots")
    playable = {f["name"] for f in list_files() if f["playable"]}
    clean = {}
    for sid, entry in slots.items():
        if sid not in SLOT_IDS:
            raise ValueError(f"unknown slot {sid!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"{sid}: expected clips and an expression")
        clips, expression = entry.get("clips", []), entry.get("expression", "")
        if not isinstance(clips, list) or not all(isinstance(c, str) for c in clips):
            raise ValueError(f"{sid}: clips must be a list of file names")
        if len(clips) > MAX_CLIPS_PER_SLOT:
            raise ValueError(f"{sid}: at most {MAX_CLIPS_PER_SLOT} clips")
        for name in clips:
            if name not in playable:  # a bare file name that exists in animations/; nothing else gets through
                raise ValueError(f"{sid}: {name!r} isn't a playable animation in the animations folder")
        if not isinstance(expression, str) or not EXPRESSION.match(expression):
            raise ValueError(f"{sid}: the expression must be a short name (letters, digits, underscore)")
        clean[sid] = _slot(list(dict.fromkeys(clips)), expression)
    return clean


def save(body: dict) -> dict:
    clean = validate(body.get("slots"))
    merged = {**load(), **clean}
    path = _map_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps({"slots": merged}, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return state()


def state() -> dict:
    return {"slots": SLOTS, "files": list_files(), "map": load()}
