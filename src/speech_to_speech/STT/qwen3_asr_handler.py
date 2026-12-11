from __future__ import annotations

import inspect
import logging
from time import perf_counter
from typing import Any, Iterator, Optional

import numpy as np
import torch
import transformers
from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

from speech_to_speech.pipeline.console import console
from speech_to_speech.pipeline.handler_types import STTIn, STTOut
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription
from speech_to_speech.STT.base_stt_handler import BaseSTTHandler
from speech_to_speech.utils.mlx_lock import MLXLockContext
from speech_to_speech.utils.utils import TORCH_DEVICES, resolve_device

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
DEFAULT_LANGUAGE = "en"
SAMPLE_RATE = 16000

# The processor owns the language table: it validates forced languages against it and the
# model emits these names before ``<asr_text>`` when it identifies the language itself.
SUPPORTED_LANGUAGES = list(LANGUAGE_CODE_TO_NAME)
_LANGUAGE_NAME_TO_CODE = {name.lower(): code for code, name in LANGUAGE_CODE_TO_NAME.items()}


def language_to_code(language: Optional[str]) -> Optional[str]:
    """Map a language name or ISO code to the ISO code Qwen3-ASR supports. Unknown values give ``None``."""
    if not language:
        return None
    normalized = language.strip().lower()
    if normalized in LANGUAGE_CODE_TO_NAME:
        return normalized
    return _LANGUAGE_NAME_TO_CODE.get(normalized)


def resolve_torch_dtype(torch_dtype: str, device: str) -> torch.dtype:
    """Turn ``auto`` into the dtype that runs well on ``device``; keep an explicit choice as is."""
    if torch_dtype != "auto":
        return getattr(torch, torch_dtype)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.startswith("mps"):
        return torch.float16
    return torch.float32


def _accepts_prompt(processor: Any) -> bool:
    """Transformers 5.15 added ``prompt`` to ``apply_transcription_request``; 5.14 rejects it."""
    return "prompt" in inspect.signature(processor.apply_transcription_request).parameters


class Qwen3ASRSTTHandler(BaseSTTHandler):
    """Speech to text with a Qwen3-ASR checkpoint through Transformers.

    Language policy: with ``language="auto"`` the model identifies the language on
    every final turn and the code is reported with the ``-auto`` suffix. Progressive
    windows are short and fool the language ID, so they reuse the language of the
    last final turn instead. A forced language is passed on every request.
    """

    use_mlx = False

    def setup(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        torch_dtype: str = "auto",
        language: Optional[str] = "auto",
        prompt: Optional[str] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        revision: Optional[str] = None,
    ) -> None:
        logger.info("Loading Qwen3-ASR STT model: %s", model_name)
        self.prompt = prompt or None
        self.gen_kwargs = dict(gen_kwargs or {})
        self.configure_language(language)

        # MLX conversions run through mlx-audio on Apple Silicon. Transformers on MPS
        # took ~2.2 s for a 4 s clip (8 s+ under memory pressure); MLX takes ~0.65 s.
        self.use_mlx = model_name.startswith("mlx-community/")
        if self.use_mlx:
            from mlx_audio.stt.utils import load_model

            self.device = "mlx"
            self.model = load_model(model_name)
            self.warmup()
            return

        self.device = resolve_device(device, TORCH_DEVICES, "Qwen3-ASR")
        self.torch_dtype = resolve_torch_dtype(torch_dtype, self.device)
        self.processor = transformers.AutoProcessor.from_pretrained(model_name, revision=revision)
        if self.prompt and not _accepts_prompt(self.processor):
            logger.warning("Ignoring the Qwen3-ASR prompt: passing context needs transformers>=5.15.1.")
            self.prompt = None
        model = transformers.AutoModelForMultimodalLM.from_pretrained(
            model_name, revision=revision, dtype=self.torch_dtype
        )
        self.model = model.to(self.device).eval()
        self.warmup()

    def configure_language(self, language: Optional[str]) -> None:
        """Set the forced language, or ``None`` for per-turn detection."""
        requested = (language or "").strip()
        if requested.lower() in ("", "auto"):
            self.forced_language: Optional[str] = None
        else:
            # Pass unknown codes through: the processor validates what the checkpoint supports.
            self.forced_language = language_to_code(requested) or requested
        self.start_language = self.forced_language
        self.last_language: Optional[str] = self.forced_language

    def warmup(self) -> None:
        logger.info("Warming up %s", self.__class__.__name__)
        start = perf_counter()
        self._transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), self.forced_language)
        logger.info("%s: warmed up! time: %.3f s", self.__class__.__name__, perf_counter() - start)

    def _transcribe(self, audio: np.ndarray, language: Optional[str]) -> tuple[str, Optional[str]]:
        """Run one generation. Return the text and the language name the model identified (auto mode only)."""
        if self.use_mlx:
            return self._transcribe_mlx(audio, language)
        request: dict[str, Any] = {"audio": audio}
        if language is not None:
            request["language"] = language
        if self.prompt:
            request["prompt"] = self.prompt
        inputs = self.processor.apply_transcription_request(**request).to(self.device, self.torch_dtype)
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **self.gen_kwargs)
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]

        text = self.processor.decode(generated_ids, return_format="transcription_only")[0].strip()
        if language is not None:
            return text, None
        parsed = self.processor.decode(generated_ids, return_format="parsed")[0]
        detected = parsed.get("language") if isinstance(parsed, dict) else None
        return text, detected

    def _transcribe_mlx(self, audio: np.ndarray, language: Optional[str]) -> tuple[str, Optional[str]]:
        # The MLX model takes language names ("Hindi"), not ISO codes.
        language_name = LANGUAGE_CODE_TO_NAME.get(language, language) if language is not None else None
        gen_kwargs = dict(self.gen_kwargs)
        # mlx-audio names the Transformers ``max_new_tokens`` limit ``max_tokens``; unknown
        # keys are swallowed silently, which would let a looping decode run to 8192 tokens.
        if "max_new_tokens" in gen_kwargs:
            gen_kwargs["max_tokens"] = gen_kwargs.pop("max_new_tokens")
        with MLXLockContext(handler_name=self.__class__.__name__):
            result = self.model.generate(
                audio, language=language_name, system_prompt=self.prompt, verbose=False, **gen_kwargs
            )
        text = (getattr(result, "text", "") or "").strip()
        if language == "hi":
            # Quantized checkpoints sometimes end Hindi with the CJK full stop.
            text = text.replace("。", "।")
        if language is not None:
            return text, None
        return text, getattr(result, "language", None)

    def _final_language_code(
        self,
        detected: Optional[str],
        request_language: Optional[str] = None,
        *,
        explicit_auto: bool = False,
    ) -> str:
        if request_language is None and not explicit_auto:
            request_language = self.forced_language
        if request_language is not None:
            return request_language
        code = language_to_code(detected)
        if code is not None:
            self.last_language = code
        elif detected:
            logger.warning("Qwen3-ASR detected unsupported language: %s", detected)
        fallback = None if explicit_auto else self.last_language
        return f"{code or fallback or DEFAULT_LANGUAGE}-auto"

    def process(self, vad_audio: STTIn) -> Iterator[STTOut]:
        progressive = vad_audio.mode == "progressive"
        selected = vad_audio.runtime_config.selected_language if vad_audio.runtime_config else None
        request_language = self.forced_language if selected is None else None if selected == "auto" else selected
        if request_language is None and progressive and selected != "auto":
            request_language = self.last_language
        audio = np.asarray(vad_audio.audio, dtype=np.float32)

        start = perf_counter()
        text, detected = self._transcribe(audio, request_language)
        logger.debug(
            "Qwen3-ASR %s transcription took %.3f s for %.2f s of audio",
            vad_audio.mode,
            perf_counter() - start,
            len(audio) / SAMPLE_RATE,
        )

        if progressive:
            yield PartialTranscription.from_audio(vad_audio, text)
            return

        language_code = self._final_language_code(detected, request_language, explicit_auto=selected == "auto")
        console.print(f"[yellow]USER: {text}")
        logger.debug("Language Code Qwen3-ASR: %s", language_code)
        self._record_final_stt(vad_audio, perf_counter() - start)
        yield Transcription.from_audio(vad_audio, text, language_code)
