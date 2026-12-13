"""What Ifa is doing right now, for the avatar in the launcher.

The voice loop, the phone session and the turn runner report idle / listening / thinking; speaking is
known from the audio itself. Each spoken clip is analysed into the same five numbers the phone app's
lip-sync uses (volume plus low, low-mid, mid and high bands, every 20 ms) and laid on a timeline from the
moment it should be heard, so the avatar's mouth follows the speech.

A small WebSocket server (IFA_AVATAR_PORT, default 8791) streams this to the launcher's avatar page. It
needs the key the launcher passes in IFA_AVATAR_KEY.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

IDLE, LISTENING, THINKING, SPEAKING = "IDLE", "LISTENING", "THINKING", "SPEAKING"
NEUTRAL = "neutral"  # the mood she speaks in unless something sets another (see the avatar's Animations tab)

FFT_SIZE = 256
SMOOTHING = 0.8  # like a browser AnalyserNode, which Aikeya's lip-sync was tuned on
MIN_DB, MAX_DB = -100.0, -30.0
TICK_SEC = 0.02
PHONE_DELAY_SEC = 0.3  # the phone buffers a little before it starts playing
ONCE_ACTION_SEC = 4.0  # a one-shot action stays in the snapshot this long, so a page that reconnects doesn't replay it late


def speech_bands(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Rows of (volume, low, low-mid, mid, high), each 0-1, one row per 20 ms of audio."""
    hop = max(1, sample_rate // 50)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    frames = len(audio) // hop
    if frames == 0:
        return np.zeros((0, 5), dtype=np.float32)
    padded = np.concatenate([np.zeros(FFT_SIZE, dtype=np.float32), audio])
    ends = (np.arange(frames) + 1) * hop + FFT_SIZE
    windows = np.stack([padded[e - FFT_SIZE:e] for e in ends]) * np.hanning(FFT_SIZE).astype(np.float32)
    magnitude = np.abs(np.fft.rfft(windows, axis=1))[:, :FFT_SIZE // 2] / FFT_SIZE
    smoothed = np.empty_like(magnitude)
    previous = np.zeros(FFT_SIZE // 2, dtype=magnitude.dtype)
    for i, row in enumerate(magnitude):
        previous = SMOOTHING * previous + (1 - SMOOTHING) * row
        smoothed[i] = previous
    level = np.clip((20 * np.log10(np.maximum(smoothed, 1e-9)) - MIN_DB) / (MAX_DB - MIN_DB), 0, 1)
    bins = FFT_SIZE // 2
    bands = [(0, bins), (0, bins // 10), (bins // 10, bins // 4), (bins // 4, bins // 2), (bins // 2, bins * 3 // 4)]
    return np.stack([level[:, a:b].mean(axis=1) for a, b in bands], axis=1).astype(np.float32)


@dataclass
class _Clip:
    start: float
    bands: np.ndarray

    @property
    def end(self) -> float:
        return self.start + len(self.bands) * TICK_SEC


class Presence:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._phase = IDLE
        self._clips: list[_Clip] = []
        self._subtitle = ""
        self._emotion = NEUTRAL
        self._state = ""
        self._action: dict | None = None
        self._action_seq = 0
        self._outfit: dict | None = None
        self._animations: dict | None = None

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def set_action(self, action: dict | None) -> None:
        """An action from the state machine ({id, clip, kind}) for the avatar to play, or None to end it."""
        with self._lock:
            self._action_seq += 1
            self._action = {**action, "seq": self._action_seq, "at": time.monotonic()} if action else None

    def set_animations(self, animations: dict | None) -> None:
        """The state's own idle and talking clips ({idle: [...], talking: [...]}), or None for the built-in ones."""
        with self._lock:
            self._animations = animations

    def set_outfit(self, outfit: dict | None) -> None:
        """The outfit she should be wearing ({id, model}), or None for her usual model."""
        with self._lock:
            self._outfit = {"id": outfit["id"], "model": outfit["model"]} if outfit and outfit.get("model") else None

    def set_emotion(self, emotion: str) -> None:
        with self._lock:
            self._emotion = emotion or NEUTRAL

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def subtitle(self, text: str) -> None:
        with self._lock:
            self._subtitle = text

    def heard(self, audio: np.ndarray, sample_rate: int, delay: float = 0.0) -> None:
        """Ifa's voice, which starts being heard in about `delay` seconds (after anything already queued)."""
        bands = speech_bands(audio, sample_rate)
        now = time.monotonic()
        with self._lock:
            self._clips = [c for c in self._clips if c.end > now]
            start = max([now + delay] + [c.end for c in self._clips])
            self._clips.append(_Clip(start, bands))

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            clip = next((c for c in self._clips if c.start <= now < c.end), None)
            speaking = clip is not None or any(c.start > now for c in self._clips)
            bands = None
            if clip is not None:
                bands = [round(float(v), 3) for v in clip.bands[int((now - clip.start) / TICK_SEC)]]
            action = self._action
            if action and action["kind"] == "once" and now - action["at"] > ONCE_ACTION_SEC:
                action = None
            return {
                "phase": SPEAKING if speaking else self._phase,
                "state": self._state,
                "outfit": self._outfit,
                "animations": self._animations,
                "action": {k: action[k] for k in ("id", "clip", "kind", "seq")} if action else None,
                "bands": bands,
                "subtitle": self._subtitle if speaking else "",
                "emotion": self._emotion if speaking else NEUTRAL,
            }


PRESENCE = Presence()


def start_avatar_server() -> None:
    """Serve the presence stream to the launcher's avatar page, if the launcher asked for it."""
    key = os.environ.get("IFA_AVATAR_KEY", "").strip()
    if not key:
        return
    port = int(os.environ.get("IFA_AVATAR_PORT", "8791"))
    threading.Thread(target=_serve, args=(key, port), name="ifa-avatar", daemon=True).start()


def _serve(key: str, port: int) -> None:
    from aiohttp import web

    async def avatar(request):
        if request.query.get("key") != key:
            return web.json_response({"error": "wrong key"}, status=401)
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        last, last_sent = None, 0.0
        try:
            while not ws.closed:
                state = PRESENCE.snapshot()
                now = time.monotonic()
                # Every tick while she talks; otherwise only on a change (and now and then, to stay fresh).
                if state["bands"] is not None or state != last or now - last_sent > 2:
                    await ws.send_str(json.dumps(state))
                    last, last_sent = state, now
                await asyncio.sleep(TICK_SEC)
        except (ConnectionError, RuntimeError):
            pass
        return ws

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = web.Application()
    app.router.add_get("/avatar", avatar)
    from ifa.core import states  # here, not at the top: states imports this module

    states.add_routes(app, key)
    runner = web.AppRunner(app, access_log=None)
    try:
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "0.0.0.0", port).start())
    except OSError as exc:
        print(f"[avatar] couldn't open port {port}: {exc}")
        return
    print(f"[avatar] streaming Ifa's state on port {port}")
    loop.run_forever()
