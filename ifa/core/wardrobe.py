"""Her outfits: named changes of clothes, each a model file in aikeya/models/.

They are defined in the launcher's Wardrobe tab and saved in `wardrobe.json` next to the models (kept out of git with
them). Ifa reads the list here to tell the model which outfits exist and when each suits, to apply a state's outfit,
and to act on a `[wear: id]` tag. The avatar page does the actual change of model.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AVATAR_DIR = REPO_ROOT / "launcher" / "static" / "avatar" / "aikeya"
WARDROBE_FILE = AVATAR_DIR / "wardrobe.json"
MODELS_DIR = AVATAR_DIR / "models"
ID = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


def control_enabled() -> bool:
    """IFA_WARDROBE_CONTROL: may Ifa change her own outfit (by state or by her own choice)?"""
    return os.environ.get("IFA_WARDROBE_CONTROL", "1").strip().lower() not in {"0", "false", "no", "off"}


def load_outfits(path: Path | None = None, models: Path | None = None) -> list[dict]:
    """[{id, label, model, when}] for the outfits whose model file exists; [] when there are none."""
    try:
        data = json.loads((path or WARDROBE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw = data.get("outfits") if isinstance(data, dict) else None
    folder = models or MODELS_DIR
    outfits = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        outfit_id, model = item.get("id"), item.get("model")
        if not (isinstance(outfit_id, str) and ID.match(outfit_id) and isinstance(model, str) and (folder / model).is_file()):
            continue
        if any(o["id"] == outfit_id for o in outfits):
            continue
        outfits.append({"id": outfit_id, "label": str(item.get("label") or outfit_id)[:40],
                        "model": model, "when": " ".join(str(item.get("when") or "").split())[:160]})
    return outfits
