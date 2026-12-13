"""The animation files she can play: what is in `aikeya/animations/`, for the States tab's pickers."""
from __future__ import annotations

from launcher import avatar_assets

PLAYABLE = {".vrma", ".bvh"}  # the page plays .vrma directly and retargets .bvh when it loads
LISTED = PLAYABLE | {".fbx"}  # shown, so people know why a file isn't offered


def list_files() -> list[dict]:
    folder = avatar_assets.DIR / "animations"
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in LISTED]
    return [{"name": p.name, "size": p.stat().st_size, "playable": p.suffix.lower() in PLAYABLE}
            for p in sorted(files, key=lambda p: p.name.lower())]
