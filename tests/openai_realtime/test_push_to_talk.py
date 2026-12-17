from types import SimpleNamespace

import pytest

from speech_to_speech.api.openai_realtime import push_to_talk as ptt_module
from speech_to_speech.api.openai_realtime.audio_client import RealtimeAudioClientConfig
from speech_to_speech.api.openai_realtime.push_to_talk import PushToTalk, TurnState


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(playing: list[bool] | None = None) -> tuple[PushToTalk, FakeClock, list[str]]:
    clock = FakeClock()
    messages: list[str] = []
    state = playing if playing is not None else [False]
    ptt = PushToTalk(playback_active=lambda: state[0], show=messages.append, clock=clock)
    return ptt, clock, messages


def event(kind: str, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **fields)


def test_microphone_is_silenced_until_enter() -> None:
    ptt, _, _ = make()
    chunk = b"\x01\x02\x03\x04"
    assert ptt.state is TurnState.WAITING
    assert ptt.gate(chunk) == b"\x00" * len(chunk)
    ptt.press()
    assert ptt.state is TurnState.LISTENING
    assert ptt.gate(chunk) == chunk


def test_full_cycle_waits_for_playback_to_finish() -> None:
    playing = [False]
    ptt, _, messages = make(playing)
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.speech_started"))
    ptt.handle_event(event("input_audio_buffer.committed"))
    assert ptt.state is TurnState.THINKING
    assert not ptt.mic_open

    ptt.handle_event(event("response.created"))
    assert ptt.state is TurnState.SPEAKING
    playing[0] = True
    ptt.handle_event(event("response.done"))
    ptt.tick()
    assert ptt.state is TurnState.SPEAKING  # reply still playing

    playing[0] = False
    ptt.tick()
    assert ptt.state is TurnState.WAITING
    assert messages[-1].startswith("Press Enter to speak")


def test_enter_is_ignored_while_answering() -> None:
    ptt, _, messages = make()
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.committed"))
    ptt.press()
    assert ptt.state is TurnState.THINKING
    assert "wait for the answer" in messages[-1]


def test_no_speech_returns_to_waiting() -> None:
    ptt, clock, messages = make()
    ptt.press()
    clock.now = ptt_module.NO_SPEECH_TIMEOUT_S + 0.1
    ptt.tick()
    assert ptt.state is TurnState.WAITING
    assert messages[-1].startswith("No speech heard.")


def test_speech_in_progress_does_not_time_out() -> None:
    ptt, clock, _ = make()
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.speech_started"))
    clock.now = ptt_module.NO_SPEECH_TIMEOUT_S + 5
    ptt.tick()
    assert ptt.state is TurnState.LISTENING


def test_empty_transcript_returns_to_waiting() -> None:
    ptt, _, messages = make()
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.committed"))
    ptt.handle_event(event("conversation.item.input_audio_transcription.completed", transcript="  "))
    assert ptt.state is TurnState.WAITING
    assert messages[-1].startswith("Didn't catch that.")


def test_missing_response_returns_to_waiting() -> None:
    ptt, clock, messages = make()
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.committed"))
    clock.now = ptt_module.NO_RESPONSE_TIMEOUT_S + 0.1
    ptt.tick()
    assert ptt.state is TurnState.WAITING
    assert messages[-1].startswith("No answer came back.")


def test_cancelled_response_still_returns_to_waiting() -> None:
    ptt, _, _ = make()
    ptt.press()
    ptt.handle_event(event("input_audio_buffer.committed"))
    ptt.handle_event(event("response.created"))
    ptt.handle_event(event("response.done", response=SimpleNamespace(status="cancelled")))
    ptt.tick()
    assert ptt.state is TurnState.WAITING


def test_push_to_talk_rejects_echo_cancellation() -> None:
    with pytest.raises(ValueError, match="push-to-talk"):
        RealtimeAudioClientConfig(push_to_talk=True, echo_cancellation=True)


def test_push_to_talk_defaults_off() -> None:
    assert RealtimeAudioClientConfig().push_to_talk is False
