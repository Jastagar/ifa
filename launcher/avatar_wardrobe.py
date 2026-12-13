"""Her outfit: which .vrm model is worn, and which of its parts are hidden. Edited in the launcher's Wardrobe tab.

An outfit is a model file in `aikeya/models/` (export one per outfit from VRoid Studio and the like). Every
outfit shares the humanoid skeleton, so all animations keep working. Models that keep clothes as separate parts
(a jacket, shoes, glasses) can also have those parts hidden.

The page reads `aikeya/wardrobe.json`, kept next to the models in the gitignored `aikeya/` folder:
    {"model": "outfit2.vrm", "hidden": {"outfit2.vrm": ["Tops_01_CLOTH"]},
     "outfits": [{"id": "party", "label": "Party", "model": "dress.vrm", "when": "parties and celebrations"}]}
`model` is the outfit she wears unless told otherwise. `outfits` are named changes of clothes Ifa herself can switch to
(see ifa/core/wardrobe.py).
No file means the default model with everything shown. The phone app reads the same file from its own bundled copy.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from launcher import avatar_assets

PART = re.compile(r"^[A-Za-z0-9_ ().+\-]{1,80}$")
MAX_HIDDEN_PER_MODEL = 64
MAX_OUTFITS = 12
OUTFIT_ID = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


def _models_dir() -> Path:
    return avatar_assets.DIR / "models"


def _wardrobe_path() -> Path:
    return avatar_assets.DIR / "wardrobe.json"


def list_models() -> list[dict]:
    folder = _models_dir()
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".vrm"]
    return [{"name": p.name, "size": p.stat().st_size} for p in sorted(files, key=lambda p: p.name.lower())]


def load() -> dict:
    data: dict = {}
    try:
        loaded = json.loads(_wardrobe_path().read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):
        pass
    model = data.get("model") if isinstance(data.get("model"), str) else ""
    hidden = data.get("hidden") if isinstance(data.get("hidden"), dict) else {}
    outfits = [o for o in data.get("outfits", []) if isinstance(o, dict)] if isinstance(data.get("outfits"), list) else []
    return {"model": model, "hidden": {k: [p for p in v if isinstance(p, str)] for k, v in hidden.items()
                                      if isinstance(k, str) and isinstance(v, list)},
            "outfits": [{"id": str(o.get("id", "")), "label": str(o.get("label", "")), "model": str(o.get("model", "")),
                         "when": str(o.get("when", ""))} for o in outfits]}


def validate(body: dict) -> dict:
    models = {m["name"] for m in list_models()}
    model = body.get("model", "")
    if not isinstance(model, str) or (model and model not in models):
        raise ValueError(f"{model!r} isn't a .vrm file in the models folder")
    hidden = body.get("hidden", {})
    if not isinstance(hidden, dict):
        raise ValueError("hidden must map each model to a list of part names")
    clean: dict[str, list[str]] = {}
    for name, parts in hidden.items():
        if name not in models:
            continue  # a model that was removed; drop its choices
        if not isinstance(parts, list) or not all(isinstance(p, str) for p in parts):
            raise ValueError(f"{name}: parts must be a list of names")
        if len(parts) > MAX_HIDDEN_PER_MODEL:
            raise ValueError(f"{name}: at most {MAX_HIDDEN_PER_MODEL} hidden parts")
        for part in parts:
            if not PART.match(part):
                raise ValueError(f"{name}: {part!r} isn't a valid part name")
        if parts:
            clean[name] = list(dict.fromkeys(parts))
    return {"model": model, "hidden": clean, "outfits": _validate_outfits(body.get("outfits", []), models)}


def _validate_outfits(raw: object, models: set[str]) -> list[dict]:
    if not isinstance(raw, list) or len(raw) > MAX_OUTFITS:
        raise ValueError(f"outfits must be a list of at most {MAX_OUTFITS}")
    outfits = []
    for item in raw:
        outfit_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(outfit_id, str) or not OUTFIT_ID.match(outfit_id):
            raise ValueError(f"outfit id {outfit_id!r}: use lowercase letters, digits and underscores, starting with a letter")
        if any(o["id"] == outfit_id for o in outfits):
            raise ValueError(f"outfit id {outfit_id!r} appears twice")
        model, label, when = item.get("model"), item.get("label", outfit_id), item.get("when", "")
        if not isinstance(model, str) or model not in models:
            raise ValueError(f"{outfit_id}: {model!r} isn't a .vrm file in the models folder")
        if not isinstance(label, str) or not isinstance(when, str):
            raise ValueError(f"{outfit_id}: the name and the 'when' must be text")
        label, when = " ".join(label.split())[:40] or outfit_id, " ".join(when.split())
        if len(when) > 160:
            raise ValueError(f"{outfit_id}: the 'when' is longer than 160 characters")
        outfits.append({"id": outfit_id, "label": label, "model": model, "when": when})
    return outfits


def save(body: dict) -> dict:
    clean = validate(body)
    path = _wardrobe_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return state()


def state() -> dict:
    return {"models": list_models(), "wardrobe": load()}
