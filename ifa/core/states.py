"""Ifa's character states: a small state machine the language model drives.

A state is a bundle you define in `states.json` (your own copy; `states.example.json` is the starting point):

  - a prompt, added to what the model is told only while she is in this state,
  - a default mood for the avatar, and optionally an outfit to put on when she enters it,
  - optionally her own idle and talking animations while she is in it (otherwise the built-in ones),
  - actions she may do here (a clip to play, and a line saying when to do it),
  - transitions: the states she may move to from here, each with a plain-sentence condition.

Every turn the model gets a short state note listing exactly those actions and exits. It answers by writing tags in
its reply: `[do: dance]` performs an action, `[go: playful]` changes state. The tags are never spoken or shown. A tag
that isn't allowed from the current state is ignored and logged, so the model can't invent states or actions.

The current state is kept here (and saved in `ifa_state.json`, so it survives a restart); the avatar and the phone
only follow it.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path

from ifa.core import moods, wardrobe
from ifa.services.presence import NEUTRAL, PRESENCE

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "states.json"
EXAMPLE_FILE = REPO_ROOT / "states.example.json"
RUNTIME_FILE = REPO_ROOT / "ifa_state.json"

ID = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
CLIP = re.compile(r"^[^/\\]{1,80}\.(?:vrma|bvh)$", re.IGNORECASE)
KINDS = ("once", "loop", "hold")
MAX_STATES, MAX_ACTIONS, MAX_TRANSITIONS, MAX_CLIPS = 12, 8, 6, 10
ANIMATION_SETS = ("idle", "talking")
MAX_LABEL, MAX_PROMPT, MAX_WHEN = 40, 1200, 160


def enabled() -> bool:
    return os.environ.get("IFA_STATES", "1").strip().lower() not in {"0", "false", "no", "off"}


# ---- the file ----------------------------------------------------------------------------------------------------

def validate(config: object) -> dict:
    """The config cleaned up, or ValueError saying what's wrong."""
    if not isinstance(config, dict) or not isinstance(config.get("states"), list):
        raise ValueError("the file needs a \"states\" list")
    raw_states = config["states"]
    if not raw_states:
        raise ValueError("define at least one state")
    if len(raw_states) > MAX_STATES:
        raise ValueError(f"at most {MAX_STATES} states")
    ids = []
    for raw in raw_states:
        sid = raw.get("id") if isinstance(raw, dict) else None
        if not isinstance(sid, str) or not ID.match(sid):
            raise ValueError(f"state id {sid!r}: use lowercase letters, digits and underscores, starting with a letter")
        if sid in ids:
            raise ValueError(f"state id {sid!r} appears twice")
        ids.append(sid)

    states = []
    for raw in raw_states:
        sid = raw["id"]
        label = _text(raw.get("label", sid), MAX_LABEL, f"{sid}: label") or sid
        prompt = _text(raw.get("prompt", ""), MAX_PROMPT, f"{sid}: prompt")
        mood = raw.get("mood", "")
        if mood and mood not in moods.MOODS:
            raise ValueError(f"{sid}: mood must be one of {', '.join(moods.MOODS)} or empty")
        outfit = raw.get("outfit", "")
        if outfit and (not isinstance(outfit, str) or not ID.match(outfit)):
            raise ValueError(f"{sid}: outfit must be an outfit id (lowercase letters, digits, underscores) or empty")
        animations = _animation_sets(raw.get("animations", {}), sid)
        actions, transitions = [], []
        raw_actions, raw_transitions = raw.get("actions", []), raw.get("transitions", [])
        if not isinstance(raw_actions, list) or len(raw_actions) > MAX_ACTIONS:
            raise ValueError(f"{sid}: actions must be a list of at most {MAX_ACTIONS}")
        if not isinstance(raw_transitions, list) or len(raw_transitions) > MAX_TRANSITIONS:
            raise ValueError(f"{sid}: transitions must be a list of at most {MAX_TRANSITIONS}")
        for action in raw_actions:
            aid = action.get("id") if isinstance(action, dict) else None
            if not isinstance(aid, str) or not ID.match(aid):
                raise ValueError(f"{sid}: action id {aid!r} must be lowercase letters, digits and underscores")
            if any(a["id"] == aid for a in actions):
                raise ValueError(f"{sid}: action {aid!r} appears twice")
            clip, kind = action.get("clip", ""), action.get("kind", "once")
            if clip and (not isinstance(clip, str) or not CLIP.match(clip)):
                raise ValueError(f"{sid}/{aid}: clip must be a .vrma or .bvh file name")
            if kind not in KINDS:
                raise ValueError(f"{sid}/{aid}: kind must be one of {', '.join(KINDS)}")
            actions.append({"id": aid, "clip": clip, "kind": kind,
                            "when": _text(action.get("when", ""), MAX_WHEN, f"{sid}/{aid}: when")})
        for transition in raw_transitions:
            target = transition.get("to") if isinstance(transition, dict) else None
            if target not in ids or target == sid:
                raise ValueError(f"{sid}: a transition must go to a different, existing state (got {target!r})")
            if any(t["to"] == target for t in transitions):
                raise ValueError(f"{sid}: two transitions to {target!r}")
            transitions.append({"to": target, "when": _text(transition.get("when", ""), MAX_WHEN, f"{sid}->{target}: when")})
        states.append({"id": sid, "label": label, "prompt": prompt, "mood": mood, "outfit": outfit,
                       "animations": animations, "actions": actions, "transitions": transitions})

    default = config.get("default", ids[0])
    if default not in ids:
        raise ValueError(f"default state {default!r} doesn't exist")
    return {"default": default, "states": states}


def _animation_sets(raw: object, sid: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{sid}: animations must be an object with idle and talking lists")
    sets = {}
    for name in ANIMATION_SETS:
        clips = raw.get(name, [])
        if not isinstance(clips, list) or len(clips) > MAX_CLIPS:
            raise ValueError(f"{sid}: {name} animations must be a list of at most {MAX_CLIPS} files")
        for clip in clips:
            if not isinstance(clip, str) or not CLIP.match(clip):
                raise ValueError(f"{sid}: {clip!r} in {name} animations must be a .vrma or .bvh file name")
        sets[name] = list(dict.fromkeys(clips))
    return sets


def _text(value: object, limit: int, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where} must be text")
    value = " ".join(value.split()) if limit <= MAX_WHEN else value.strip()
    if len(value) > limit:
        raise ValueError(f"{where} is longer than {limit} characters")
    return value


def load_config(path: Path | None = None, example: Path | None = None) -> dict | None:
    """Your states.json if it is there and valid, else the example, else None (states off)."""
    for candidate, name in ((path or CONFIG_FILE, "states.json"), (example or EXAMPLE_FILE, "states.example.json")):
        try:
            return validate(json.loads(candidate.read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            print(f"[state] couldn't use {name}: {exc}", flush=True)
    return None


def save_config(config: object, path: Path | None = None) -> dict:
    clean = validate(config)
    target = path or CONFIG_FILE
    temp = target.with_name(target.name + ".part")
    temp.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, target)
    return clean


# ---- the machine -------------------------------------------------------------------------------------------------

class StateMachine:
    def __init__(self, config_path: Path | None = None, example_path: Path | None = None,
                 runtime_path: Path | None = None) -> None:
        self._config_path, self._example_path = config_path, example_path
        self._runtime_path = runtime_path or RUNTIME_FILE
        self._lock = threading.RLock()
        self._decisions: deque[dict] = deque(maxlen=40)
        self._config: dict | None = None
        self._by_id: dict[str, dict] = {}
        self._current = ""
        self._held: dict | None = None  # a loop or hold action that is still going
        self._outfit = ""  # the outfit she is wearing, by id ("" = her usual model)
        self.reload()

    # -- config and persistence
    def reload(self) -> None:
        with self._lock:
            self._config = load_config(self._config_path, self._example_path)
            self._by_id = {s["id"]: s for s in (self._config or {}).get("states", [])}
            saved = self._read_runtime()
            state = saved.get("state")
            self._current = state if state in self._by_id else (self._config or {}).get("default", "")
            self._outfit = saved["outfit"] if isinstance(saved.get("outfit"), str) else ""
            held = saved.get("held")
            action = self._action(self._current, held.get("id")) if isinstance(held, dict) else None
            self._held = _event_for(action) if action and action["kind"] != "once" else None

    def _read_runtime(self) -> dict:
        try:
            data = json.loads(self._runtime_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_runtime(self) -> None:
        try:
            self._runtime_path.write_text(json.dumps({"state": self._current, "held": self._held, "outfit": self._outfit}), encoding="utf-8")
        except OSError as exc:
            print(f"[state] couldn't save the current state: {exc}", flush=True)

    @property
    def active(self) -> bool:
        return enabled() and bool(self._by_id)

    def publish(self) -> None:
        """Tell the avatar where things stand (at startup, and after a reload)."""
        with self._lock:
            PRESENCE.set_outfit(self._outfit_info())
            PRESENCE.set_animations(self._animations_info())
            if not self.active:
                return
            PRESENCE.set_state(self._current)
            PRESENCE.set_action(self._held)

    # -- what the model is told
    def baseline_mood(self) -> str:
        with self._lock:
            return (self._by_id.get(self._current) or {}).get("mood") or NEUTRAL if self.active else NEUTRAL

    def block(self) -> str:
        """What she is told this turn: the state note (prompt, actions, exits) and the wardrobe note (outfits)."""
        with self._lock:
            return self._state_note() + self._wardrobe_note()

    def _wardrobe_note(self) -> str:
        outfits = wardrobe.load_outfits() if wardrobe.control_enabled() else []
        if not outfits:
            return ""
        current = next((o for o in outfits if o["id"] == self._outfit), None)
        lines = [f'[Ifa wardrobe note, not from the user. You are wearing "{current["label"]}".' if current
                 else "[Ifa wardrobe note, not from the user. You are in your usual clothes.",
                 "You can change into another outfit by writing its tag exactly as shown, only when it really suits the occasion "
                 "(a work call, a party). Most replies change nothing:"]
        lines += [f'- [wear: {o["id"]}] ({o["label"]}): {o["when"] or "when it suits"}' for o in outfits if o["id"] != self._outfit]
        lines.append("These tags are never spoken.]\n")
        return "\n".join(lines)

    def _state_note(self) -> str:
        state = self._by_id.get(self._current) if self.active else None
        if not state:
            return ""
        lines = [f'[Ifa state note, not from the user. You are in the state "{state["label"]}" ({state["id"]}).']
        if state["prompt"]:
            lines.append(state["prompt"])
        if state["mood"]:
            lines.append(f'Your mood right now is {state["mood"]}.')
        lines.append("If Sir asks how you are or what you are up to, answer from this state in your own words; never read this note out.")
        if self._held:
            lines.append(f'You are still doing "{self._held["id"]}" ({self._held["kind"]}).')
        if state["actions"]:
            lines.append("Actions you can do now. Write the tag exactly as shown. Most replies use none:")
            lines += [f'- [do: {a["id"]}]: {a["when"] or "when it fits"}' for a in state["actions"]]
        if state["transitions"]:
            lines.append("Changes of state you can make. Write the tag exactly as shown, never a number, and only when the "
                         "condition really holds. Most replies change nothing:")
            lines += [f'- [go: {t["to"]}] ({self._by_id[t["to"]]["label"]}): {t["when"] or "when it fits"}'
                      for t in state["transitions"]]
        lines.append("These tags are never spoken.]\n")
        return "\n".join(lines)

    # -- what the model does
    def apply(self, kind: str, ident: str, source: str = "model") -> list[dict]:
        """Act on a [go: id] or [do: id] tag. Returns the events to send on (empty when it wasn't allowed)."""
        with self._lock:
            if kind == "wear":
                return self._apply_wear(ident, source)
            if not self.active:
                return []
            state = self._by_id[self._current]
            if kind == "go":
                allowed = next((t for t in state["transitions"] if t["to"] == ident), None)
                if not allowed:
                    return self._reject(source, kind, ident, f'not an exit from "{self._current}"')
                return self._enter(ident, source)
            action = self._action(self._current, ident)
            if not action:
                return self._reject(source, kind, ident, f'not an action in "{self._current}"')
            event = _event_for(action)
            self._held = event if action["kind"] != "once" else None
            self._save_runtime()
            self._log(source, kind, ident, True, "")
            PRESENCE.set_action(event)
            return [dict(event, type="action")]

    def force(self, state_id: str, source: str = "launcher") -> list[dict]:
        """Move to a state regardless of its exits (for testing from the launcher)."""
        with self._lock:
            if not self.active or state_id not in self._by_id:
                return []
            return self._enter(state_id, source)

    def _enter(self, state_id: str, source: str) -> list[dict]:
        self._current, self._held = state_id, None
        self._save_runtime()
        self._log(source, "go", state_id, True, "")
        PRESENCE.set_state(state_id)
        PRESENCE.set_action(None)
        PRESENCE.set_animations(self._animations_info())
        events = [{"type": "state", "state": state_id, "label": self._by_id[state_id]["label"]},
                  {"type": "action", "id": None}, self._animations_event()]
        mood = self._by_id[state_id]["mood"]
        if mood:
            PRESENCE.set_emotion(mood)
        outfit = self._by_id[state_id]["outfit"]
        if outfit and wardrobe.control_enabled():
            events += self._apply_wear(outfit, source)
        return events

    def _apply_wear(self, ident: str, source: str) -> list[dict]:
        if not wardrobe.control_enabled():
            return self._reject(source, "wear", ident, "outfit control is off")
        outfit = next((o for o in wardrobe.load_outfits() if o["id"] == ident), None)
        if not outfit:
            return self._reject(source, "wear", ident, "no such outfit")
        if ident == self._outfit:
            return self._reject(source, "wear", ident, "already wearing it")
        self._outfit = ident
        self._save_runtime()
        self._log(source, "wear", ident, True, "")
        PRESENCE.set_outfit(outfit)
        return [self._outfit_event(outfit)]

    def _animations_info(self) -> dict | None:
        """The current state's own idle and talking clips, or None when it has none (the built-in ones play)."""
        sets = (self._by_id.get(self._current) or {}).get("animations") if self.active else None
        return sets if sets and any(sets.values()) else None

    def _animations_event(self) -> dict:
        sets = self._animations_info() or {}
        return {"type": "animations", **{name: sets.get(name, []) for name in ANIMATION_SETS}}

    def animations_event(self) -> dict:
        """Her animations for the current state, for a phone that has just joined or started a turn."""
        with self._lock:
            return self._animations_event()

    def _outfit_info(self) -> dict | None:
        if not self._outfit or not wardrobe.control_enabled():
            return None
        return next((o for o in wardrobe.load_outfits() if o["id"] == self._outfit), None)

    @staticmethod
    def _outfit_event(outfit: dict | None) -> dict:
        return {"type": "outfit", "id": outfit["id"] if outfit else None, "model": outfit["model"] if outfit else None}

    def outfit_event(self) -> dict:
        """Where her outfit stands, for a phone that has just joined or started a turn."""
        with self._lock:
            return self._outfit_event(self._outfit_info())

    def _action(self, state_id: str, action_id: object) -> dict | None:
        state = self._by_id.get(state_id) or {}
        return next((a for a in state.get("actions", []) if a["id"] == action_id), None)

    # -- the log
    def _reject(self, source: str, kind: str, ident: str, why: str) -> list[dict]:
        self._log(source, kind, ident, False, why)
        return []

    def _log(self, source: str, kind: str, ident: str, ok: bool, note: str) -> None:
        entry = {"time": time.strftime("%H:%M:%S"), "source": source, "kind": kind, "id": ident,
                 "ok": ok, "state": self._current, "note": note}
        self._decisions.append(entry)
        verdict = "accepted" if ok else f"ignored ({note})"
        print(f"[state] {source}: {kind} {ident} {verdict}; now in {self._current}", flush=True)

    def snapshot(self) -> dict:
        with self._lock:
            state = self._by_id.get(self._current) or {}
            return {"enabled": self.active, "state": self._current, "label": state.get("label", ""),
                    "held": self._held, "outfit": self._outfit, "decisions": list(self._decisions)[::-1]}


def _event_for(action: dict) -> dict:
    return {"id": action["id"], "clip": action["clip"], "kind": action["kind"]}


MACHINE = StateMachine()


# ---- the avatar's HTTP side (the launcher's States tab reads and drives it) -----------------------------------------

def add_routes(app, key: str) -> None:
    """GET /state shows where she is; POST /state forces a state, performs an action, or reloads the config."""
    from aiohttp import web

    async def get_state(request):
        if request.query.get("key") != key:
            return web.json_response({"error": "wrong key"}, status=401)
        return web.json_response(MACHINE.snapshot())

    async def post_state(request):
        if request.query.get("key") != key:
            return web.json_response({"error": "wrong key"}, status=401)
        try:
            body = await request.json()
        except ValueError:
            return web.json_response({"error": "expected JSON"}, status=400)
        if body.get("reload"):
            MACHINE.reload()
            MACHINE.publish()
        elif isinstance(body.get("state"), str):
            MACHINE.force(body["state"])
        elif isinstance(body.get("do"), str):
            MACHINE.apply("do", body["do"], source="launcher")
        return web.json_response(MACHINE.snapshot())

    app.router.add_get("/state", get_state)
    app.router.add_post("/state", post_state)
