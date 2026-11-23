from __future__ import annotations

import unicodedata

import pytest

from src.config import PreprocessingConfig
from src.preprocessing import TextPreprocessor, resolve_tokenizer


def test_nfc_and_nfd_vietnamese_normalize_identically() -> None:
    text_nfc = unicodedata.normalize("NFC", "Tiếng Việt hòa bình câu hỏi?")
    text_nfd = unicodedata.normalize("NFD", "Tiếng Việt hòa bình câu hỏi?")
    assert text_nfc != text_nfd

    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )

    out_nfc = preprocessor.process(text_nfc)
    out_nfd = preprocessor.process(text_nfd)
    assert out_nfc == out_nfd
    assert unicodedata.is_normalized("NFC", out_nfd)


def test_cleans_extra_whitespace_and_invisible_characters() -> None:
    raw = "  \ufeffLàm\u200b sao\xa0\tđể   học\n\ntốt? \u200c "
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        )
    )

    assert preprocessor.clean(raw) == "Làm sao để học tốt?"


def test_word_segmentation_enabled_uses_injected_tokenizer() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=True,
            lowercase=False,
            prefix="",
            tokenizer_backend="auto",
        ),
        tokenizer_fn=lambda text: text.replace("câu hỏi", "câu_hỏi"),
    )

    assert preprocessor.process("Đây là câu hỏi mẫu?") == "Đây là câu_hỏi mẫu?"


def test_word_segmentation_enabled_with_real_pyvi_segments_vietnamese() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=True,
            lowercase=False,
            prefix="",
            tokenizer_backend="pyvi",
        )
    )

    result = preprocessor.process("Làm sao để phát hiện câu hỏi trùng lặp?")
    assert "Làm_sao" in result
    assert "câu_hỏi" in result or "trùng_lặp" in result


def test_word_segmentation_disabled_with_prefix_adds_prefix_without_underscores() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=False,
            prefix="query: ",
            tokenizer_backend="auto",
        )
    )

    result = preprocessor.process("Làm sao để học tốt?")
    assert result == "query: Làm sao để học tốt?"
    assert "_" not in result


def test_lowercase_option_lowercases_vietnamese_text() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=True,
            prefix="",
            tokenizer_backend="auto",
        )
    )

    assert preprocessor.process("HỌC TỐT Tiếng Việt!") == "học tốt tiếng việt!"


@pytest.mark.parametrize("raw", ["", "   ", "\t\n  ", "\u200b\ufeff\xa0"])
def test_empty_and_whitespace_only_inputs_return_empty_string(raw: str) -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=True,
            lowercase=False,
            prefix="query: ",
            tokenizer_backend="auto",
        )
    )

    assert preprocessor.process(raw) == ""


def test_process_batch_preserves_order_and_consistency() -> None:
    preprocessor = TextPreprocessor(
        PreprocessingConfig(
            use_word_segmentation=False,
            lowercase=True,
            prefix="query: ",
            tokenizer_backend="auto",
        )
    )
    inputs = ["  Câu hỏi 1? ", "", "CÂU HỎI 2?"]
    assert preprocessor.process_batch(inputs) == [preprocessor.process(x) for x in inputs]


def test_from_config_builds_working_preprocessor() -> None:
    cfg = PreprocessingConfig(
        use_word_segmentation=True,
        lowercase=False,
        prefix="",
        tokenizer_backend="auto",
    )
    preprocessor = TextPreprocessor.from_config(cfg)
    result = preprocessor.process("Sinh viên học lập trình như thế nào?")
    assert "Sinh_viên" in result or "lập_trình" in result


def test_resolve_tokenizer_raises_for_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer_backend"):
        resolve_tokenizer("nonexistent")
