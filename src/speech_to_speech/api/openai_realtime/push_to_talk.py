"""Press-Enter-to-talk turn control for the packaged audio client.

The microphone is closed by default. Pressing Enter opens it for one user turn;
it closes as soon as the server commits that turn, stays closed while the reply
is generated and played, and the client then waits for the next Enter press.

While closed, the client sends silence rather than nothing: the server's VAD
and turn detection are driven by incoming audio, so silence lets a pending turn
finish normally and can never start a new one.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import sys
import time
from collections.abc import AsyncGenerator, Callable
from threading import Event
from typing import Any, Optional, TextIO

from speech_to_speech.api.openai_realtime.voice_controls import has_terminal_arrows

logger = logging.getLogger(__name__)

# Return to waiting if Enter was pressed but no speech started in this time.
NO_SPEECH_TIMEOUT_S = 10.0
# Return to waiting if a committed turn produced no response in this time.
NO_RESPONSE_TIMEOUT_S = 45.0
_POLL_S = 0.1


class TurnState(enum.Enum):
    WAITING = "waiting"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


def has_terminal_keys(stream: TextIO | None = None) -> bool:
    return has_terminal_arrows(stream)


async def enter_presses(stream: TextIO | None = None) -> AsyncGenerator[None, None]:
    """Yield once per Enter key on a POSIX TTY; restore the terminal on every exit path."""

    stream = stream if stream is not None else sys.stdin
    if not has_terminal_keys(stream):
        return
    import termios
    import tty

    loop = asyncio.get_running_loop()
    fd = stream.fileno()
    previous = termios.tcgetattr(fd)
    chunks: asyncio.Queue[bytes] = asyncio.Queue()
    registered = False

    def readable() -> None:
        try:
            data = os.read(fd, 64)
        except OSError:
            data = b""
        chunks.put_nowait(data)
        if not data:
            loop.remove_reader(fd)

    try:
        # cbreak keeps ISIG, so Ctrl+C still reaches the normal shutdown handler,
        # and stops typed keys from echoing into the conversation display.
        tty.setcbreak(fd)
        loop.add_reader(fd, readable)
        registered = True
        while data := await chunks.get():
            for _ in range(data.count(b"\n") + data.count(b"\r")):
                yield
    finally:
        if registered:
            loop.remove_reader(fd)
        termios.tcsetattr(fd, termios.TCSANOW, previous)


class PushToTalk:
    """Track one listen → think → speak cycle per Enter press."""

    def __init__(
        self,
        *,
        playback_active: Callable[[], bool],
        show: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._playback_active = playback_active
        self._show = show
        self._clock = clock
        self.state = TurnState.WAITING
        self._state_since = clock()
        self._heard_speech = False
        self._response_done = False

    @property
    def mic_open(self) -> bool:
        return self.state is TurnState.LISTENING

    def gate(self, chunk: bytes) -> bytes:
        """Pass microphone audio while listening; otherwise send equal-length silence."""
        return chunk if self.mic_open else bytes(len(chunk))

    def prompt(self) -> None:
        self._show("Press Enter to speak (Ctrl+C stops).")

    def _set(self, state: TurnState, message: Optional[str] = None) -> None:
        self.state = state
        self._state_since = self._clock()
        if message is not None:
            self._show(message)

    def press(self) -> None:
        if self.state is TurnState.WAITING:
            self._heard_speech = False
            self._response_done = False
            self._set(TurnState.LISTENING, "Listening… speak now, then pause.")
        elif self.state is TurnState.LISTENING:
            self._show("Already listening… speak now, then pause.")
        else:
            self._show("Please wait for the answer to finish, then press Enter.")

    def _back_to_waiting(self, reason: Optional[str] = None) -> None:
        self._set(TurnState.WAITING)
        if reason:
            self._show(f"{reason} Press Enter to speak (Ctrl+C stops).")
        else:
            self.prompt()

    def handle_event(self, event: Any) -> None:
        kind = getattr(event, "type", None)
        if kind == "input_audio_buffer.speech_started" and self.state is TurnState.LISTENING:
            self._heard_speech = True
        elif kind == "input_audio_buffer.committed" and self.state is TurnState.LISTENING:
            self._set(TurnState.THINKING, "Thinking… (microphone off)")
        elif kind == "conversation.item.input_audio_transcription.completed" and self.state is TurnState.THINKING:
            if not (getattr(event, "transcript", "") or "").strip():
                self._back_to_waiting("Didn't catch that.")
        elif kind == "response.created" and self.state in (TurnState.LISTENING, TurnState.THINKING):
            self._response_done = False
            self._set(TurnState.SPEAKING, "Answering… (microphone off)")
        elif kind == "response.done" and self.state is TurnState.SPEAKING:
            self._response_done = True

    def tick(self) -> None:
        """Advance time-based transitions; call regularly."""
        elapsed = self._clock() - self._state_since
        if self.state is TurnState.LISTENING and not self._heard_speech and elapsed >= NO_SPEECH_TIMEOUT_S:
            self._back_to_waiting("No speech heard.")
        elif self.state is TurnState.THINKING and elapsed >= NO_RESPONSE_TIMEOUT_S:
            self._back_to_waiting("No answer came back.")
        elif self.state is TurnState.SPEAKING and self._response_done and not self._playback_active():
            self._back_to_waiting()

    async def run(self, stop_event: Event) -> None:
        """Read Enter presses and drive timers until the session stops."""

        async def timers() -> None:
            while not stop_event.is_set():
                self.tick()
                await asyncio.sleep(_POLL_S)

        timer_task = asyncio.create_task(timers())
        try:
            keys = enter_presses()
            try:
                async for _ in keys:
                    self.press()
            finally:
                await keys.aclose()
        except (OSError, ValueError, NotImplementedError):
            logger.debug("Terminal Enter key unavailable", exc_info=True)
        try:
            # stdin EOF must not disconnect a working audio session.
            while not stop_event.is_set():
                await asyncio.sleep(_POLL_S)
        finally:
            timer_task.cancel()
            await asyncio.gather(timer_task, return_exceptions=True)
