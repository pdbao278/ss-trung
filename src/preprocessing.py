from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable

from src.config import PreprocessingConfig

_MULTISPACE_RE = re.compile(r"\s+")
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")


def remove_vietnamese_diacritics(text: str) -> str:
    """Strip Vietnamese tone/vowel diacritics and convert đ/Đ to d/D for accent-drop augment."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    stripped = stripped.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", stripped)


def _load_pyvi_tokenizer() -> Callable[[str], str]:
    from pyvi import ViTokenizer

    return ViTokenizer.tokenize


def _load_underthesea_tokenizer() -> Callable[[str], str]:
    from underthesea import word_tokenize

    def _tokenize(text: str) -> str:
        return str(word_tokenize(text, format="text"))

    return _tokenize


def resolve_tokenizer_with_name(backend: str) -> tuple[str, Callable[[str], str]]:
    """Resolve both concrete backend name and segmentation function."""
    if backend == "pyvi":
        return "pyvi", _load_pyvi_tokenizer()
    if backend == "underthesea":
        return "underthesea", _load_underthesea_tokenizer()
    if backend == "auto":
        try:
            return "pyvi", _load_pyvi_tokenizer()
        except ImportError:
            try:
                return "underthesea", _load_underthesea_tokenizer()
            except ImportError as exc:
                raise ImportError(
                    "No Vietnamese word tokenizer installed. Install 'pyvi' or 'underthesea'."
                ) from exc
    raise ValueError(f"Unsupported tokenizer_backend: {backend!r}")


def resolve_tokenizer(backend: str) -> Callable[[str], str]:
    """Resolve a Vietnamese word-segmentation function for the requested backend."""
    _, fn = resolve_tokenizer_with_name(backend)
    return fn


class TextPreprocessor:
    """Vietnamese text normalizer and conditional word segmenter shared across train and serve."""

    def __init__(
        self,
        config: PreprocessingConfig,
        tokenizer_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config
        if config.use_word_segmentation:
            if tokenizer_fn is not None:
                self._segmenter_name = "custom"
                self._tokenizer_fn: Callable[[str], str] | None = tokenizer_fn
            else:
                self._segmenter_name, self._tokenizer_fn = resolve_tokenizer_with_name(
                    config.tokenizer_backend
                )
        else:
            self._segmenter_name = "none"
            self._tokenizer_fn = None

    @property
    def segmenter_name(self) -> str:
        """Return concrete word segmenter identifier used by this preprocessor."""
        return self._segmenter_name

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
