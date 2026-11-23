from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable

from src.config import PreprocessingConfig

_MULTISPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def _load_pyvi_tokenizer() -> Callable[[str], str]:
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize


def _load_underthesea_tokenizer() -> Callable[[str], str]:
    from underthesea import word_tokenize

    def _tokenize(text: str) -> str:
        return str(word_tokenize(text, format="text"))

    return _tokenize


def resolve_tokenizer(backend: str) -> Callable[[str], str]:
    """Resolve a Vietnamese word-segmentation function for the requested backend."""
    if backend == "pyvi":
        return _load_pyvi_tokenizer()
    if backend == "underthesea":
        return _load_underthesea_tokenizer()
    if backend == "auto":
        try:
            return _load_pyvi_tokenizer()
        except ImportError:
            try:
                return _load_underthesea_tokenizer()
            except ImportError as exc:
                raise ImportError(
                    "No Vietnamese word tokenizer installed. Install 'pyvi' or 'underthesea'."
                ) from exc
    raise ValueError(f"Unsupported tokenizer_backend: {backend!r}")


class TextPreprocessor:
    """Vietnamese text normalizer and conditional word segmenter shared across train and serve."""

    def __init__(
        self,
        config: PreprocessingConfig,
        tokenizer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config
        if config.use_word_segmentation:
            self._tokenizer_fn = (
                tokenizer_fn
                if tokenizer_fn is not None
                else resolve_tokenizer(config.tokenizer_backend)
            )
        else:
            self._tokenizer_fn = None

    @classmethod
    def from_config(cls, config: PreprocessingConfig) -> TextPreprocessor:
        """Create a TextPreprocessor from a validated PreprocessingConfig."""
        return cls(config=config)

    def clean(self, text: str) -> str:
        """Normalize Unicode to NFC, remove invisible chars, and collapse whitespace."""
        normalized = unicodedata.normalize("NFC", text)
        cleaned = _INVISIBLE_CHARS_RE.sub("", normalized)
        cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
        if self.config.lowercase:
            cleaned = cleaned.lower()
        return cleaned

    def process(self, text: str) -> str:
        """Run full preprocessing: clean -> optional word segmentation -> optional prefix."""
        cleaned = self.clean(text)
        if not cleaned:
            return ""
        if self.config.use_word_segmentation and self._tokenizer_fn is not None:
            cleaned = _MULTISPACE_RE.sub(" ", self._tokenizer_fn(cleaned)).strip()
            if not cleaned:
                return ""
        if self.config.prefix:
            return f"{self.config.prefix}{cleaned}"
        return cleaned

    def process_batch(self, texts: Iterable[str]) -> list[str]:
        """Preprocess an iterable of texts preserving order."""
        return [self.process(text) for text in texts]
