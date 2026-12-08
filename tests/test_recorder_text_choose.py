from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.recorder.text_choose import (
    apply_text_choice_hard_rules,
    build_choice_candidates,
    choose_text_input_with_llm,
    is_masked_ocr_text,
    needs_llm_text_choice,
    texts_equivalent,
)


def test_texts_equivalent_ignores_case_and_trailing_caret() -> None:
    assert texts_equivalent("Chrome", "chrome")
    assert texts_equivalent("office|", "office")
    assert not texts_equivalent("winwinmaster7", "winmaster7")


def test_is_masked_ocr_text() -> None:
    assert is_masked_ocr_text("********")
    assert is_masked_ocr_text("••••")
    assert not is_masked_ocr_text("password")
    assert not is_masked_ocr_text("")


def test_needs_llm_text_choice_skips_hard_rule_paths() -> None:
    assert not needs_llm_text_choice(
        {
            "recorded_text": "chrome",
            "ocr_text": "Chrome",
            "ocr_options": ["Chrome"],
            "source": "recorded",
        }
    )
    assert not needs_llm_text_choice(
        {
            "recorded_text": "!QAZ2wsx",
            "ocr_text": "********",
            "ocr_options": ["********"],
            "source": "recorded",
        }
    )
    assert not needs_llm_text_choice(
        {
            "recorded_text": "",
            "ocr_text": "你好",
            "ocr_options": ["你好"],
            "source": "ocr",
        }
    )
    assert not needs_llm_text_choice(
        {
            "recorded_text": "a",
            "ocr_text": "b",
            "ocr_options": ["b"],
            "source": "user",
        }
    )
    assert not needs_llm_text_choice(
        {
            "recorded_text": "offioffice",
            "uia_text": "office",
            "ocr_text": "office",
            "source": "recorded",
        }
    )


def test_needs_llm_text_choice_skips_chinese_and_english_disagreement() -> None:
    # Chinese OCR → hard rule picks OCR; no LLM.
    assert not needs_llm_text_choice(
        {
            "recorded_text": "2832u04cj842k7g6c.4",
            "ocr_text": "打電話的時候",
            "ocr_options": ["打電話的時候"],
            "source": "recorded",
        }
    )
    # English recorded → hard rule picks recorded; no LLM.
    assert not needs_llm_text_choice(
        {
            "recorded_text": "winwinmaster7",
            "ocr_text": "winmaster7",
            "ocr_options": ["winmaster7"],
            "source": "recorded",
        }
    )


def test_apply_hard_rules_prefers_uia_focused_value() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "offioffice",
            "uia_text": "office",
            "ocr_text": "office",
            "ocr_options": ["office"],
            "resolved_text": "offioffice",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "office"
    assert updated["source"] == "uia"
    assert "UIA" in updated["reason"]


def test_apply_hard_rules_skips_truncated_uia_prefix_of_recorded() -> None:
    """Chrome ValuePattern lag: truncated UIA must not beat longer recorded."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "Stephen Curry",
            "uia_text": "Stephen Curr",
            "ocr_text": "Stephen Curry",
            "ocr_options": ["Stephen Curry"],
            "ime": {"chinese": False, "lang_id": 1028},
            "resolved_text": "Stephen Curr",
            "source": "uia",
            "reason": "prefer UIA focused value",
        }
    )
    assert updated["resolved_text"] == "Stephen Curry"
    assert updated["source"] == "recorded"
    assert updated["uia_text"] == "Stephen Curr"

    # OCR disagreement must not block the recorded-prefix exception.
    updated_no_ocr_agree = apply_text_choice_hard_rules(
        {
            "recorded_text": "Stephen Curry",
            "uia_text": "Stephen Curr",
            "ocr_text": "Stephen Carry",
            "ocr_options": ["Stephen Carry"],
            "ime": {"chinese": False, "lang_id": 1028},
            "resolved_text": "Stephen Curr",
            "source": "uia",
            "reason": "prefer UIA focused value",
        }
    )
    assert updated_no_ocr_agree["resolved_text"] == "Stephen Curry"
    assert updated_no_ocr_agree["source"] == "recorded"


def test_apply_hard_rules_prefers_short_uia_over_longer_cjk_ocr() -> None:
    """Strict UIA-first: non-empty UIA wins even when CJK OCR is a longer extension."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "jt",
            "uia_text": "今天",
            "ocr_text": "今天是|作麼日子",
            "ocr_options": ["今天是|作麼日子"],
            "resolved_text": "今天是|作麼日子",
            "source": "ocr",
            "reason": "Chinese typing; prefer OCR",
        }
    )
    assert updated["resolved_text"] == "今天"
    assert updated["source"] == "uia"
    assert "UIA" in updated["reason"]


def test_apply_hard_rules_skips_empty_uia() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "offioffice",
            "uia_text": "   ",
            "ocr_text": "office",
            "ocr_options": ["office"],
            "resolved_text": "offioffice",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "offioffice"
    assert updated["source"] == "recorded"
    assert "English" in updated["reason"]


def test_apply_hard_rules_prefers_ocr_for_chinese() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "nihao",
            "uia_text": None,
            "ocr_text": "你好",
            "ocr_options": ["你好"],
            "resolved_text": "nihao",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "你好"
    assert updated["source"] == "ocr"
    assert "Chinese" in updated["reason"]


def test_apply_hard_rules_english_ime_keeps_recorded_despite_cjk_ocr() -> None:
    """Event_004 case: English IME typing must not latch onto UI chrome OCR."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "123456",
            "uia_text": None,
            "ime": {"chinese": False, "lang_id": 0x0409},
            "ocr_text": "3",
            "ocr_options": ["公式", "導覽", "3"],
            "resolved_text": "123456",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "123456"
    assert updated["source"] == "recorded"
    assert "English IME" in updated["reason"]


def test_apply_hard_rules_english_ime_prefers_ocr_digit_prefix_extension() -> None:
    """zh→en wipe left digits on screen; OCR recovers recorded + digit prefix."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "joseph",
            "uia_text": None,
            "ime": {"chinese": False, "lang_id": 1028},
            "ocr_text": "123joseph<",
            "ocr_options": ["[檔案] 索引標籤", "123joseph<", "文字預測: 關閉"],
            "resolved_text": "joseph",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "123joseph"
    assert updated["source"] == "ocr"
    assert "non-letter prefix" in updated["reason"]


def test_apply_hard_rules_english_ime_ignores_ocr_letter_prefix_extension() -> None:
    """Nearby chrome ending with the typed word must not override recorded."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "joseph",
            "uia_text": None,
            "ime": {"chinese": False, "lang_id": 1028},
            "ocr_text": "xxjoseph",
            "ocr_options": ["xxjoseph", "文件1"],
            "resolved_text": "joseph",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "joseph"
    assert updated["source"] == "recorded"
    assert updated["reason"] == "English IME; prefer recorded"


def test_apply_hard_rules_chinese_ime_prefers_cjk_ocr() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "nihao",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 0x0804},
            "ocr_text": "你好",
            "ocr_options": ["你好"],
            "resolved_text": "nihao",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "你好"
    assert updated["source"] == "ocr"
    assert "Chinese IME" in updated["reason"]


def test_apply_hard_rules_chinese_ime_without_cjk_ocr_keeps_recorded() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "123456",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 0x0804},
            "ocr_text": "123456",
            "ocr_options": ["123456"],
            "resolved_text": "123456",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "123456"
    assert updated["source"] == "recorded"
    assert "recorded matches OCR" in updated["reason"]


def test_apply_hard_rules_chinese_ime_keeps_digits_despite_cjk_chrome() -> None:
    """Event_004: Chinese IME + digits must not latch onto nearby Word chrome OCR."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "123456",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "[檔案] 索引標籤",
            "ocr_options": [
                "[檔案] 索引標籤",
                "123456",
                "啟用 Windows",
                "移至 [設定] 以啟用 windows·",
            ],
            "resolved_text": "[檔案] 索引標籤",
            "source": "ocr",
            "reason": "Chinese IME; prefer OCR",
        }
    )
    assert updated["resolved_text"] == "123456"
    assert updated["source"] == "recorded"
    assert "recorded matches OCR" in updated["reason"]


def test_apply_hard_rules_chinese_ime_literal_digits_without_ocr_match() -> None:
    """Digits under 中 stay recorded even when OCR only sees CJK chrome."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "123456",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "[檔案] 索引標籤",
            "ocr_options": ["[檔案] 索引標籤", "啟用 Windows"],
            "resolved_text": "[檔案] 索引標籤",
            "source": "ocr",
            "reason": "Chinese IME; prefer OCR",
        }
    )
    assert updated["resolved_text"] == "123456"
    assert updated["source"] == "recorded"
    assert "literal recorded" in updated["reason"]


def test_apply_hard_rules_chinese_ime_prefers_primary_cjk_ocr() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "nihao",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 0x0804},
            "ocr_text": "你好",
            "ocr_options": ["你好", "[檔案] 索引標籤"],
            "resolved_text": "nihao",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "你好"
    assert updated["source"] == "ocr"
    assert "Chinese IME; prefer OCR" in updated["reason"]


def test_apply_hard_rules_zhuyin_corrects_wrong_sound_ocr() -> None:
    """Word event_004: OCR 合天 must not win over Zhuyin rup wu0 → 今天."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "1234567rup wu0 ",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "1234567合天",
            "ocr_options": ["1234567合天"],
            "resolved_text": "1234567合天",
            "source": "ocr",
            "reason": "Chinese IME; prefer OCR",
        }
    )
    assert updated["resolved_text"] == "1234567今天"
    assert updated["source"] == "zhuyin"
    assert "Zhuyin" in updated["reason"]
    assert updated.get("zhuyin_text") == "1234567今天"
    assert updated.get("zhuyin_ocr_compatible") is False


def test_apply_hard_rules_zhuyin_glued_week_phrase() -> None:
    """Glued Zhuyin + OCR misread → reconciled 今天是星期幾?."""
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "rup wu0 g4vu/ rfu6ru3?",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "合天是是期幾?",
            "ocr_options": ["合天是是期幾?"],
            "resolved_text": "rup wu0 g4vu/ rfu6ru3?",
            "source": "recorded",
            "reason": "",
        }
    )
    assert updated["resolved_text"] == "今天是星期幾?"
    assert updated["source"] == "zhuyin"
    assert updated.get("needs_vision_text") is not True


def test_needs_llm_text_choice_true_when_vision_requested() -> None:
    assert needs_llm_text_choice(
        {
            "recorded_text": "zzzz",
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "測試",
            "ocr_options": ["測試"],
            "source": "ocr",
            "needs_vision_text": True,
        }
    )


def test_apply_hard_rules_zhuyin_keeps_matching_ocr_jintian() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "1234567rup wu0 ",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 0x0404},
            "ocr_text": "1234567今天",
            "ocr_options": ["1234567今天"],
            "resolved_text": "1234567rup wu0 ",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "1234567今天"
    assert updated["source"] == "ocr"
    assert "confirms OCR" in updated["reason"]


def test_apply_hard_rules_zhuyin_keeps_homophone_ocr_jin() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "rup wu0 ",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": "金天",
            "ocr_options": ["金天"],
            "resolved_text": "rup wu0 ",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "金天"
    assert updated["source"] == "ocr"
    assert "confirms OCR" in updated["reason"]


def test_apply_hard_rules_zhuyin_without_ocr_uses_decode() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "rup wu0 ",
            "uia_text": None,
            "ime": {"chinese": True, "lang_id": 1028},
            "ocr_text": None,
            "ocr_options": [],
            "resolved_text": "rup wu0 ",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "今天"
    assert updated["source"] == "zhuyin"


def test_build_choice_candidates_includes_zhuyin_text() -> None:
    cands = build_choice_candidates(
        {
            "recorded_text": "rup wu0 ",
            "uia_text": None,
            "zhuyin_text": "今天",
            "ocr_text": "合天",
            "ocr_options": ["合天"],
        }
    )
    assert cands[0] == "rup wu0"
    assert "今天" in cands
    assert "合天" in cands


def test_needs_llm_text_choice_skips_when_ime_present() -> None:
    assert not needs_llm_text_choice(
        {
            "recorded_text": "123456",
            "ime": {"chinese": False},
            "ocr_text": "公式",
            "ocr_options": ["公式"],
            "source": "recorded",
        }
    )
    assert not needs_llm_text_choice(
        {
            "recorded_text": "nihao",
            "ime": {"chinese": True},
            "ocr_text": "你好",
            "ocr_options": ["你好"],
            "source": "recorded",
        }
    )


def test_apply_hard_rules_prefers_recorded_for_english_disagreement() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "winwinmaster7",
            "uia_text": None,
            "ocr_text": "winmaster7",
            "ocr_options": ["winmaster7"],
            "resolved_text": "winwinmaster7",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "winwinmaster7"
    assert updated["source"] == "recorded"
    assert "English" in updated["reason"]


def test_apply_hard_rules_prefers_recorded_for_masked_ocr() -> None:
    updated = apply_text_choice_hard_rules(
        {
            "recorded_text": "!QAZ2wsx",
            "ocr_text": "********",
            "ocr_options": ["********"],
            "resolved_text": "!QAZ2wsx",
            "source": "recorded",
            "reason": "prefer recorded",
        }
    )
    assert updated["resolved_text"] == "!QAZ2wsx"
    assert updated["source"] == "recorded"
    assert "masked" in updated["reason"]


def test_build_choice_candidates_includes_uia_after_recorded() -> None:
    candidates = build_choice_candidates(
        {
            "recorded_text": "offioffice",
            "uia_text": "office",
            "ocr_text": "office",
            "ocr_options": ["office"],
        }
    )
    assert candidates == ["offioffice", "office"]


def test_build_choice_candidates_drops_masked_ocr() -> None:
    candidates = build_choice_candidates(
        {
            "recorded_text": "secret",
            "ocr_text": "******",
            "ocr_options": ["******", "secret"],
        }
    )
    assert candidates == ["secret"]


@pytest.mark.asyncio
async def test_choose_text_input_with_llm_skips_when_hard_rules_decide() -> None:
    resolution = {
        "recorded_text": "winwinmaster7",
        "ocr_text": "winmaster7",
        "ocr_options": ["winmaster7"],
        "resolved_text": "winwinmaster7",
        "source": "recorded",
        "reason": "prefer recorded",
    }
    with patch(
        "src.recorder.text_choose.request_json_with_retry",
        new=AsyncMock(),
    ) as mock_llm:
        updated = await choose_text_input_with_llm(resolution)

    mock_llm.assert_not_awaited()
    assert updated["resolved_text"] == "winwinmaster7"
    assert updated["source"] == "recorded"


@pytest.mark.asyncio
async def test_choose_skips_llm_when_texts_agree() -> None:
    resolution = {
        "recorded_text": "chrome",
        "ocr_text": "Chrome|",
        "ocr_options": ["Chrome|"],
        "resolved_text": "chrome",
        "source": "recorded",
        "reason": "prefer recorded",
    }
    with patch(
        "src.recorder.text_choose.request_json_with_retry",
        new=AsyncMock(),
    ) as mock_llm:
        updated = await choose_text_input_with_llm(resolution)

    mock_llm.assert_not_awaited()
    assert updated["resolved_text"] == "chrome"
    assert updated["source"] == "recorded"


@pytest.mark.asyncio
async def test_choose_skips_llm_for_chinese_ocr() -> None:
    resolution = {
        "recorded_text": "nihao",
        "ocr_text": "你好",
        "ocr_options": ["你好"],
        "resolved_text": "nihao",
        "source": "recorded",
        "reason": "prefer recorded",
    }
    with patch(
        "src.recorder.text_choose.request_json_with_retry",
        new=AsyncMock(),
    ) as mock_llm:
        updated = await choose_text_input_with_llm(resolution)

    mock_llm.assert_not_awaited()
    assert updated["resolved_text"] == "你好"
    assert updated["source"] == "ocr"
