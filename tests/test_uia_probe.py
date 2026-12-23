"""Unit tests for ``src.recorder.uia_probe`` (EFP, walks, inputs/scrollbars)."""

from __future__ import annotations

import os
import time

from src.recorder.uia_probe import (
    UIA_CONTROL_TYPE_SUFFIX,
    _LABELED_TEXT_CONTROL_TYPES,
    _UIA_BUTTON_CONTROL_TYPE_ID,
    _UIA_CHECKBOX_CONTROL_TYPE_ID,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_CREATE_AND_CONDITION,
    _UIA_CUSTOM_CONTROL_TYPE_ID,
    _UIA_DATAGRID_CONTROL_TYPE_ID,
    _UIA_DATAITEM_CONTROL_TYPE_ID,
    _UIA_DOCUMENT_CONTROL_TYPE_ID,
    _UIA_EDIT_CONTROL_TYPE_ID,
    _UIA_LIST_CONTROL_TYPE_ID,
    _UIA_LISTITEM_CONTROL_TYPE_ID,
    _UIA_SCROLLBAR_CONTROL_TYPE_ID,
    _UIA_THUMB_CONTROL_TYPE_ID,
    _UIA_FIND_ALL_BUILD_CACHE,
    _UIA_FIND_FIRST,
    _UIA_HEADER_CONTROL_TYPE_ID,
    _UIA_HEADERITEM_CONTROL_TYPE_ID,
    _UIA_INPUT_CONTROL_TYPE_IDS,
    _UIA_PANE_CONTROL_TYPE_ID,
    _UIA_RADIOBUTTON_CONTROL_TYPE_ID,
    _UIA_SPLITBUTTON_CONTROL_TYPE_ID,
    _UIA_TABITEM_CONTROL_TYPE_ID,
    _UIA_TEXT_CONTROL_TYPE_ID,
    _UIA_TREEITEM_CONTROL_TYPE_ID,
    attach_findall_timing,
    bind_findall_timing,
    bring_uia_named_element_into_view,
    canonicalize_uia_shell_status_label,
    compose_uia_input_landmark_label,
    control_type_token_from_id,
    element_from_point_name_value,
    efp_payload_belongs_to_flyout,
    efp_payload_is_behind_flyout_fallthrough,
    efp_payload_is_child_hosting_container,
    efp_payload_is_combo_list_part,
    efp_payload_is_scrollbar_part,
    efp_payload_is_usable_labeled_leaf,
    efp_payload_opens_uia_hub,
    flyout_hwnd_at_point,
    is_child_hosting_container_control_type,
    is_input_host_control_type,
    select_efp_point_child_promotee,
    filter_uia_input_rects,
    filter_uia_scrollbar_rects,
    control_type_id_from_token,
    _bring_uia_named_element_into_view_impl,
    _unique_data_item_hit_by_value,
    _find_uia_leaf_by_efp_path_impl,
    _resolve_ancestor_scope_element,
    uia_value_matches,
    find_uia_data_item_by_name,
    find_uia_elements_by_name,
    is_oversized_uia_rect,
    is_uia_input_container_rect,
    is_usable_uia_landmark_label,
    merge_nested_element_boxes,
    snapshot_efp_label_covered,
    snapshot_uia_screen,
    split_uia_name_value_label,
    summarize_findall_timing,
    uia_label_combine_name_value,
    uia_label_prefer_value,
    uia_shell_status_names_agree,
    uia_snapshot_covers_efp_at_point,
    uia_snapshot_has_rich_labels,
    uia_snapshot_image_local,
    usable_covering_snapshot_text_labels,
)
from package_patch import patch_package_global


def test_uia_input_control_type_ids_include_combobox_and_pane() -> None:
    assert _UIA_EDIT_CONTROL_TYPE_ID in _UIA_INPUT_CONTROL_TYPE_IDS
    assert _UIA_DOCUMENT_CONTROL_TYPE_ID in _UIA_INPUT_CONTROL_TYPE_IDS
    assert _UIA_COMBOBOX_CONTROL_TYPE_ID in _UIA_INPUT_CONTROL_TYPE_IDS
    assert _UIA_PANE_CONTROL_TYPE_ID in _UIA_INPUT_CONTROL_TYPE_IDS


def test_control_type_token_from_id_maps_edit_hosts_to_input() -> None:
    assert control_type_token_from_id(_UIA_EDIT_CONTROL_TYPE_ID) == "input"
    assert control_type_token_from_id(_UIA_COMBOBOX_CONTROL_TYPE_ID) == "combo_box"
    assert control_type_token_from_id(_UIA_BUTTON_CONTROL_TYPE_ID) == "button"
    assert control_type_token_from_id(_UIA_TEXT_CONTROL_TYPE_ID) == "text"
    assert control_type_token_from_id(None) == ""


def test_control_type_token_from_id_maps_child_hosting_containers() -> None:
    """Pane/Document/Tree/Group keep distinct tokens (not folded into input)."""
    assert control_type_token_from_id(_UIA_PANE_CONTROL_TYPE_ID) == "pane"
    assert control_type_token_from_id(_UIA_DOCUMENT_CONTROL_TYPE_ID) == "document"
    assert control_type_id_from_token("pane") == _UIA_PANE_CONTROL_TYPE_ID
    assert control_type_id_from_token("document") == _UIA_DOCUMENT_CONTROL_TYPE_ID
    assert is_child_hosting_container_control_type("list")
    assert is_child_hosting_container_control_type("pane")
    assert is_child_hosting_container_control_type("group")
    assert is_child_hosting_container_control_type("document")
    assert is_child_hosting_container_control_type("tree")
    assert not is_child_hosting_container_control_type("button")
    assert not is_child_hosting_container_control_type("list_item")
    assert not is_child_hosting_container_control_type("input")
    assert not is_child_hosting_container_control_type("data_item")


def test_control_type_token_from_id_maps_scrollbar_and_datagrid_official_ids() -> None:
    """ScrollBar is 50014; DataGrid is 50028 (Excel Grid/格線). Never swap them."""
    assert _UIA_SCROLLBAR_CONTROL_TYPE_ID == 50014
    assert _UIA_DATAGRID_CONTROL_TYPE_ID == 50028
    assert _UIA_DATAITEM_CONTROL_TYPE_ID == 50029
    assert _UIA_THUMB_CONTROL_TYPE_ID == 50027
    assert control_type_token_from_id(_UIA_SCROLLBAR_CONTROL_TYPE_ID) == "scrollbar"
    assert control_type_token_from_id(_UIA_DATAGRID_CONTROL_TYPE_ID) == "data_grid"
    assert control_type_token_from_id(50028) == "data_grid"
    assert control_type_token_from_id(50014) == "scrollbar"
    assert control_type_id_from_token("scrollbar") == 50014
    assert control_type_id_from_token("data_grid") == 50028


def test_control_type_token_from_id_maps_list_host() -> None:
    """Explorer Items View is UIA List; mapped so EFP can refuse it as a hub."""
    assert control_type_token_from_id(_UIA_LIST_CONTROL_TYPE_ID) == "list"
    assert control_type_token_from_id(50008) == "list"
    assert control_type_id_from_token("list") == _UIA_LIST_CONTROL_TYPE_ID
    assert control_type_token_from_id(_UIA_LISTITEM_CONTROL_TYPE_ID) == "list_item"


def test_control_type_token_from_id_maps_expanded_labeled_types() -> None:
    assert control_type_token_from_id(_UIA_TABITEM_CONTROL_TYPE_ID) == "tab_item"
    assert control_type_token_from_id(_UIA_CHECKBOX_CONTROL_TYPE_ID) == "check_box"
    assert control_type_token_from_id(_UIA_RADIOBUTTON_CONTROL_TYPE_ID) == "radio_button"
    assert control_type_token_from_id(_UIA_SPLITBUTTON_CONTROL_TYPE_ID) == "split_button"
    assert control_type_token_from_id(_UIA_HEADER_CONTROL_TYPE_ID) == "header"
    assert control_type_token_from_id(_UIA_HEADERITEM_CONTROL_TYPE_ID) == "header_item"
    assert control_type_token_from_id(_UIA_CUSTOM_CONTROL_TYPE_ID) == "custom"
    for type_id in (
        _UIA_TABITEM_CONTROL_TYPE_ID,
        _UIA_CHECKBOX_CONTROL_TYPE_ID,
        _UIA_RADIOBUTTON_CONTROL_TYPE_ID,
        _UIA_SPLITBUTTON_CONTROL_TYPE_ID,
        _UIA_HEADER_CONTROL_TYPE_ID,
        _UIA_HEADERITEM_CONTROL_TYPE_ID,
        _UIA_CUSTOM_CONTROL_TYPE_ID,
    ):
        assert type_id in _LABELED_TEXT_CONTROL_TYPES
    assert UIA_CONTROL_TYPE_SUFFIX["tab_item"] == "索引標籤"
    assert UIA_CONTROL_TYPE_SUFFIX["check_box"] == "核取方塊"
    assert UIA_CONTROL_TYPE_SUFFIX["radio_button"] == "選項按鈕"
    assert UIA_CONTROL_TYPE_SUFFIX["split_button"] == "分割按鈕"
    assert UIA_CONTROL_TYPE_SUFFIX["header"] == "標頭"
    assert UIA_CONTROL_TYPE_SUFFIX["header_item"] == "標頭項目"
    assert UIA_CONTROL_TYPE_SUFFIX["custom"] == "自訂"


def test_findall_build_cache_slot_and_timing_helpers() -> None:
    # Full vtable index for IUIAutomationElement::FindAllBuildCache.
    assert _UIA_FIND_ALL_BUILD_CACHE == 8
    # FindFirst / CreateAndCondition slots used by DataItem Name lookup.
    assert _UIA_FIND_FIRST == 5
    assert _UIA_CREATE_AND_CONDITION == 25
    with bind_findall_timing() as samples:
        from src.recorder.uia_probe import _note_findall_timing

        _note_findall_timing(elapsed_s=0.125, count=12)
        _note_findall_timing(elapsed_s=0.05, count=3)
    total_s, calls, hits = summarize_findall_timing(samples)
    assert calls == 2
    assert hits == 15
    assert abs(total_s - 0.175) < 1e-6
    stamped = attach_findall_timing(
        {"texts": [{"bbox": [1, 2, 3, 4], "text": "A"}], "inputs": [], "scrollbars": []},
        samples,
    )
    assert stamped is not None
    assert stamped["findall_s"] == 0.175
    assert stamped["findall_count"] == 15
    wall_only = attach_findall_timing(
        {"texts": [{"bbox": [1, 2, 3, 4], "text": "A"}], "inputs": [1], "scrollbars": []},
        [],
        wall_s=0.42,
    )
    assert wall_only is not None
    assert wall_only["findall_s"] == 0.42
    assert wall_only["findall_count"] == 2


def test_find_uia_data_item_by_name_rejects_empty_inputs() -> None:
    assert find_uia_data_item_by_name(0, "N15") is None
    assert find_uia_data_item_by_name(123, "") is None
    assert find_uia_data_item_by_name(123, "   ") is None
    assert find_uia_data_item_by_name(0, "電腦名稱", value="Red-Hat10") is None


def test_unique_data_item_hit_by_value_picks_single_match() -> None:
    hits = [
        ((446, 110, 130, 22), "電腦名稱", "Lannie_CentOS8", "data_item"),
        ((446, 155, 130, 22), "電腦名稱", "lannie-ubuntu-20", "data_item"),
        ((446, 179, 130, 22), "電腦名稱", "Red-Hat10", "data_item"),
    ]
    picked = _unique_data_item_hit_by_value(hits, "Red-Hat10")
    assert picked == ((446, 179, 130, 22), "電腦名稱", "Red-Hat10")


def test_unique_data_item_hit_by_value_rejects_zero_or_many() -> None:
    hits = [
        ((446, 110, 130, 22), "電腦名稱", "Lannie_CentOS8", "data_item"),
        ((446, 179, 130, 22), "電腦名稱", "Red-Hat10", "data_item"),
        ((500, 200, 130, 22), "電腦名稱", "Red-Hat10", "data_item"),
    ]
    assert _unique_data_item_hit_by_value(hits, "missing") is None
    assert _unique_data_item_hit_by_value(hits, "Red-Hat10") is None
    assert _unique_data_item_hit_by_value(hits, "") is None
    assert _unique_data_item_hit_by_value([], "Red-Hat10") is None


# Chrome hyperlink Values are page URLs. Same results page, new session tokens.
_RECORDED_PAGE_10_URL = (
    "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sca_esv=82ded7326e602344"
    "&tbm=nws&sxsrf=AKL5yDi2XGUEhS-cVxBoCNqzq126zG9Asw:1796867036795"
    "&ei=3AMaa-SJMPiM2roP4cy_2AU&start=90&sa=N"
    "&ved=2ahUKEwjk576r28eYAxV4hlYBHWHmD1s4KBDy0wN6BAgfEBU"
)
_LIVE_PAGE_10_URL = (
    "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sca_esv=82ded7326e602344"
    "&tbm=nws&sxsrf=AKL5yDg5S3TNQvQyKplEdCIJo0_65YI9TA:1796868157725"
    "&ei=PQgaa7jvK9ulvr0PjtKT4AE&start=90&sa=N"
    "&ved=2ahUKEwj4gf_B38eYAxXbkq8BHQ7pBBw4MhDy0wN6BAgfEBU"
)
_LIVE_PAGE_8_URL = _LIVE_PAGE_10_URL.replace("start=90", "start=70")


def test_uia_value_matches_url_ignores_session_params() -> None:
    assert uia_value_matches(_RECORDED_PAGE_10_URL, _LIVE_PAGE_10_URL) is True
    assert uia_value_matches(_LIVE_PAGE_10_URL, _LIVE_PAGE_10_URL) is True


def test_uia_value_matches_url_keeps_page_identity() -> None:
    # Different ``start`` is a different results page (page 8 vs page 10).
    assert uia_value_matches(_RECORDED_PAGE_10_URL, _LIVE_PAGE_8_URL) is False
    # Different host or path is a different link.
    assert (
        uia_value_matches(
            "https://example.com/a?x=1", "https://example.org/a?x=1"
        )
        is False
    )
    assert uia_value_matches("https://example.com/a", "https://example.com/b") is False


def test_uia_value_matches_plain_text_stays_strict() -> None:
    assert uia_value_matches("Red-Hat10", "Red-Hat10") is True
    assert uia_value_matches("Red-Hat10", "Lannie_CentOS8") is False
    assert uia_value_matches("Red-Hat10", "") is False
    assert uia_value_matches("https://example.com/a", "") is False
    assert uia_value_matches("https://example.com/a", "Red-Hat10") is False


def test_uia_value_matches_placeholder_hash_url() -> None:
    # YouTube guide「更多」toggle: href="#" resolves against document/base,
    # so recorded results-page URL vs live bare-root URL are the same link.
    recorded = "https://www.youtube.com/results?search_query=weather#"
    assert uia_value_matches(recorded, "https://www.youtube.com/#") is True
    assert uia_value_matches("https://www.youtube.com/#", recorded) is True
    # Different host, non-empty fragments, and non-root #-paths stay strict.
    assert (
        uia_value_matches(recorded, "https://example.com/#") is False
    )
    assert (
        uia_value_matches(
            "https://example.com/a#section", "https://example.com/#section"
        )
        is False
    )
    assert (
        uia_value_matches(
            "https://example.com/a#", "https://example.com/b#"
        )
        is False
    )


_OPEN_CUSTODIAN_PARENTS = [
    {"control_type": "combo_box"},
    {
        "control_type": "combo_box",
        "name": "保管人|ComboBox|txt_PC_Custodian",
        "automation_id": "txt_PC_Custodian",
    },
    {"control_type": "pane", "automation_id": "EditPanel"},
]
_OPEN_OU_PARENTS = [
    {"name": None, "control_type": "combo_box", "automation_id": None},
    {
        "name": "放置部門|ComboBox|txt_PC_OU",
        "control_type": "combo_box",
        "automation_id": "txt_PC_OU",
    },
    {"name": None, "control_type": "pane", "automation_id": "EditPanel"},
]


def test_resolve_ancestor_scope_prefers_named_combo_over_inner_wrapper(
    monkeypatch,
) -> None:
    """Nameless inner ComboBox must not FindFirst the first sibling field."""
    import src.recorder.uia_probe as uia_mod

    window_root = object()
    named_combo = object()
    seen: list[str] = []

    def fake_build(_automation, signature):
        name = str(signature.get("name") or "").strip()
        if name:
            return f"name:{name}"
        type_token = str(signature.get("control_type") or "").strip()
        return f"type:{type_token}" if type_token else None

    def fake_find_first(_root, cond):
        seen.append(str(cond))
        if str(cond).startswith("name:保管人"):
            return named_combo
        if str(cond) == "type:combo_box":
            raise AssertionError("type-only ComboBox FindFirst must not run")
        return None

    patch_package_global(monkeypatch, uia_mod, "_build_ancestor_scope_condition", fake_build)
    patch_package_global(monkeypatch, uia_mod, "_find_first_under", fake_find_first)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)

    found, owned = _resolve_ancestor_scope_element(
        object(), window_root, _OPEN_CUSTODIAN_PARENTS
    )
    assert found is named_combo
    assert owned is True
    assert seen == ["name:保管人|ComboBox|txt_PC_Custodian"]


def test_resolve_ancestor_scope_skips_type_only_when_named_combo_missing(
    monkeypatch,
) -> None:
    """Missing named ComboBox falls back to the window, not the first sibling."""
    import src.recorder.uia_probe as uia_mod

    window_root = object()

    def fake_build(_automation, signature):
        name = str(signature.get("name") or "").strip()
        if name:
            return f"name:{name}"
        type_token = str(signature.get("control_type") or "").strip()
        return f"type:{type_token}" if type_token else None

    def fake_find_first(_root, cond):
        if str(cond) == "type:combo_box":
            raise AssertionError("type-only ComboBox FindFirst must not run")
        return None

    patch_package_global(monkeypatch, uia_mod, "_build_ancestor_scope_condition", fake_build)
    patch_package_global(monkeypatch, uia_mod, "_find_first_under", fake_find_first)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)

    found, owned = _resolve_ancestor_scope_element(
        object(), window_root, _OPEN_CUSTODIAN_PARENTS
    )
    assert found is window_root
    assert owned is False


def test_efp_path_impl_retries_window_for_sibling_combo_open(monkeypatch) -> None:
    """Wrong ComboBox scope still unique-hits 保管人 Open via parent chain."""
    import src.recorder.uia_probe as uia_mod

    window_root = object()
    wrong_scope = object()
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: window_root)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: window_root)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (wrong_scope, True),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)

    ou_open = (
        (1529, 171, 17, 17),
        "Open",
        "",
        "split_button",
        _OPEN_OU_PARENTS,
    )
    custodian_open = (
        (1545, 204, 17, 17),
        "Open",
        "",
        "split_button",
        [
            {"name": None, "control_type": "combo_box", "automation_id": None},
            {
                "name": "保管人|ComboBox|txt_PC_Custodian",
                "control_type": "combo_box",
                "automation_id": "txt_PC_Custodian",
            },
            {"name": None, "control_type": "pane", "automation_id": "EditPanel"},
        ],
    )

    def fake_name_hits(root, *_a, **_k):
        if root is wrong_scope:
            return [ou_open]
        if root is window_root:
            return [ou_open, custodian_open]
        return []

    patch_package_global(monkeypatch, uia_mod, "_collect_name_hits_under_root", fake_name_hits)

    hit = _find_uia_leaf_by_efp_path_impl(
        42,
        "Open",
        "",
        control_type_id=_UIA_SPLITBUTTON_CONTROL_TYPE_ID,
        parents=_OPEN_CUSTODIAN_PARENTS,
    )
    assert hit == ((1545, 204, 17, 17), "Open", "", "split_button")


def test_efp_path_impl_accepts_url_value_with_new_session_params(
    monkeypatch,
) -> None:
    """Name+ControlType FindAll hit whose href differs only by session tokens."""
    import src.recorder.uia_probe as uia_mod

    sentinel = object()
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: sentinel)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: sentinel)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (sentinel, False),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)
    live_hits = [
        ((2140, 780, 40, 20), "第 10 頁", _LIVE_PAGE_10_URL, "hyperlink", []),
        ((2100, 780, 40, 20), "第 8 頁", _LIVE_PAGE_8_URL, "hyperlink", []),
    ]
    patch_package_global(
        monkeypatch,
        uia_mod, "_collect_name_hits_under_root", lambda *_a, **_k: live_hits
    )

    hit = _find_uia_leaf_by_efp_path_impl(
        42,
        "第 10 頁",
        _RECORDED_PAGE_10_URL,
        control_type_id=None,
        parents=[],
    )
    assert hit == ((2140, 780, 40, 20), "第 10 頁", _LIVE_PAGE_10_URL, "hyperlink")


def test_efp_path_impl_matches_unnamed_typed_child_in_named_wrapper_pane(
    monkeypatch,
) -> None:
    """WinForms wrapper Pane holds the Name while inner Edit has Name == ''."""
    import src.recorder.uia_probe as uia_mod

    sentinel = object()
    parents = [
        {"control_type": "pane", "name": "密碼|Textbox|txt_Password", "automation_id": "txt_Password"},
        {"name": "登入系統|Form|wmLogin", "automation_id": "wmLogin"},
    ]
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: sentinel)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: sentinel)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (sentinel, True),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)
    patch_package_global(monkeypatch, uia_mod, "_collect_name_hits_under_root", lambda *_a, **_k: [])
    patch_package_global(monkeypatch, uia_mod, "_collect_name_hits_via_raw_walker", lambda *_a, **_k: [])
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_collect_typed_hits_under_root",
        lambda *_a, **_k: [((897, 433, 158, 21), "", "", "input", parents)],
    )

    hit = _find_uia_leaf_by_efp_path_impl(
        42,
        "密碼|Textbox|txt_Password",
        "",
        control_type_id=50004,
        parents=parents,
    )
    assert hit == ((897, 433, 158, 21), "", "", "input")


def test_efp_path_impl_matches_shell_status_name_variant(monkeypatch) -> None:
    """Pinned vs running taskbar Names still resolve when the tail changed."""
    import src.recorder.uia_probe as uia_mod

    sentinel = object()
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: sentinel)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: sentinel)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (sentinel, False),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)
    patch_package_global(monkeypatch, uia_mod, "_collect_name_hits_under_root", lambda *_a, **_k: [])
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_collect_typed_hits_under_root",
        lambda *_a, **_k: [
            (
                (973, 1032, 44, 48),
                "Outlook - 1 個執行中視窗 - 已釘選",
                "",
                "button",
                [],
            ),
            (
                (1017, 1032, 44, 48),
                "Google Chrome - 2 個執行中視窗 - 已釘選",
                "",
                "button",
                [],
            ),
        ],
    )

    hit = _find_uia_leaf_by_efp_path_impl(
        42,
        "Outlook - 已釘選",
        "",
        control_type_id=_UIA_BUTTON_CONTROL_TYPE_ID,
        parents=[],
    )
    assert hit == (
        (973, 1032, 44, 48),
        "Outlook - 1 個執行中視窗 - 已釘選",
        "",
        "button",
    )


def test_efp_path_impl_rejects_ambiguous_shell_status_name(monkeypatch) -> None:
    """Two live buttons that canonicalize to the same app Name stay a miss."""
    import src.recorder.uia_probe as uia_mod

    sentinel = object()
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: sentinel)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: sentinel)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (sentinel, False),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)
    patch_package_global(monkeypatch, uia_mod, "_collect_name_hits_under_root", lambda *_a, **_k: [])
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_collect_typed_hits_under_root",
        lambda *_a, **_k: [
            ((973, 1032, 44, 48), "Outlook - 已釘選", "", "button", []),
            (
                (1020, 1032, 44, 48),
                "Outlook - 1 個執行中視窗 - 已釘選",
                "",
                "button",
                [],
            ),
        ],
    )

    hit = _find_uia_leaf_by_efp_path_impl(
        42,
        "Outlook - 已釘選",
        "",
        control_type_id=_UIA_BUTTON_CONTROL_TYPE_ID,
        parents=[],
    )
    assert hit is None


def test_efp_path_impl_rejects_wrong_page_or_ambiguous_url(monkeypatch) -> None:
    import src.recorder.uia_probe as uia_mod

    sentinel = object()
    patch_package_global(monkeypatch, uia_mod, "_coinitialize_uia", lambda: (object(), False))
    patch_package_global(monkeypatch, uia_mod, "_create_uia_automation", lambda: sentinel)
    patch_package_global(monkeypatch, uia_mod, "_element_from_handle", lambda _a, _h: sentinel)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_resolve_ancestor_scope_element",
        lambda _a, _root, _parents: (sentinel, False),
    )
    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", lambda _e: None)
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _x: None)

    def run(live_hits):
        patch_package_global(
            monkeypatch,
            uia_mod, "_collect_name_hits_under_root", lambda *_a, **_k: live_hits
        )
        return _find_uia_leaf_by_efp_path_impl(
            42,
            "第 10 頁",
            _RECORDED_PAGE_10_URL,
            control_type_id=None,
            parents=[],
        )

    # Only a page-8 href carries the name: different page identity → no hit.
    assert run([((2100, 780, 40, 20), "第 10 頁", _LIVE_PAGE_8_URL, "hyperlink", [])]) is None
    # Two equivalent page-10 links → ambiguous → no hit.
    two_same = [
        ((2140, 780, 40, 20), "第 10 頁", _LIVE_PAGE_10_URL, "hyperlink", []),
        ((2140, 900, 40, 20), "第 10 頁", _LIVE_PAGE_10_URL, "hyperlink", []),
    ]
    assert run(two_same) is None


def test_find_uia_data_item_by_name_value_uses_findall_filter(
    monkeypatch,
) -> None:
    """Non-empty value → FindAll Name hits, then unique Value post-filter."""
    import src.recorder.uia_probe as uia_mod

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())

    def fake_findall(hwnd, name, *, control_type_id=None, timeout_s=2.5):
        assert hwnd == 42
        assert name == "電腦名稱"
        assert control_type_id == uia_mod._UIA_DATAITEM_CONTROL_TYPE_ID
        return [
            ((446, 110, 130, 22), "電腦名稱", "Lannie_CentOS8", "data_item"),
            ((446, 179, 130, 22), "電腦名稱", "Red-Hat10", "data_item"),
        ]

    patch_package_global(monkeypatch, uia_mod, "find_uia_elements_by_name", fake_findall)
    hit = find_uia_data_item_by_name(42, "電腦名稱", value="Red-Hat10")
    assert hit == ((446, 179, 130, 22), "電腦名稱", "Red-Hat10")
    assert find_uia_data_item_by_name(42, "電腦名稱", value="missing") is None


def test_find_uia_elements_by_name_rejects_empty_inputs() -> None:
    assert find_uia_elements_by_name(0, "龜速的網域 (3)") == []
    assert find_uia_elements_by_name(123, "") == []
    assert find_uia_elements_by_name(123, "   ") == []


def test_bring_uia_named_element_into_view_rejects_empty_inputs() -> None:
    assert bring_uia_named_element_into_view(0, "龜速的網域 (3)") is None
    assert bring_uia_named_element_into_view(123, "") is None
    assert bring_uia_named_element_into_view(123, "   ") is None


def test_bring_uia_named_element_into_view_marshals_impl_result(
    monkeypatch,
) -> None:
    """Public API returns the worker-thread refreshed bbox tuple unchanged."""
    import src.recorder.uia_probe as uia_mod

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = ((228, 108, 125, 24), "龜速的網域 (3)", "1", "tree_item")
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _bring_uia_named_element_into_view_impl
        assert args[0] == 42
        assert args[1] == "龜速的網域 (3)"
        assert args[2] == "1"
        return expected

    monkeypatch.setattr(
        "src.recorder.uia_thread.uia_call", fake_uia_call
    )
    hit = bring_uia_named_element_into_view(
        42, "龜速的網域 (3)", value="1", control_type_id=50025
    )
    assert hit == expected
    assert len(calls) == 1


def test_bring_uia_named_element_into_view_impl_zero_size_scrolls(
    monkeypatch,
) -> None:
    """Zero-size Name hit stays eligible; ScrollIntoView then positive bbox."""
    import ctypes

    import src.recorder.uia_probe as uia_mod

    class _FakeOle:
        def CoUninitialize(self) -> None:
            return None

    patch_package_global(
        monkeypatch,
        uia_mod, "_coinitialize_uia", lambda: (_FakeOle(), True)
    )
    automation = ctypes.c_void_p(1)
    root = ctypes.c_void_p(2)
    name_cond = ctypes.c_void_p(3)
    found = ctypes.c_void_p(4)
    element = ctypes.c_void_p(5)
    patch_package_global(
        monkeypatch,
        uia_mod, "_create_uia_automation", lambda: automation
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_element_from_handle", lambda *_a, **_k: root
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_create_name_condition", lambda *_a, **_k: name_cond
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_create_control_type_condition", lambda *_a, **_k: None
    )
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda *_a, **_k: None)

    # Root has a positive window box; leaf starts with no usable bounds.
    def fake_bounds(el, *, cached=False):
        if el is root:
            return (0, 0, 800, 600)
        return None

    bound_reads = {"n": 0}

    def fake_positive(el, window_xywh):
        # First pass (candidate filter): None (zero-size). After scroll: positive.
        bound_reads["n"] += 1
        if bound_reads["n"] <= 1:
            return None
        return (100, 200, 80, 24)

    patch_package_global(monkeypatch, uia_mod, "_element_bounding_xyxy", fake_bounds)
    patch_package_global(monkeypatch, uia_mod, "_positive_xywh_from_element", fake_positive)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_label_parts",
        lambda *_a, **_k: ("葉|1", "葉", "1"),
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_element_control_type", lambda *_a, **_k: 50025
    )
    scroll_calls: list[object] = []
    focus_calls: list[object] = []

    def fake_scroll(el):
        scroll_calls.append(el)
        return True

    def fake_focus(el):
        focus_calls.append(el)
        return True

    patch_package_global(monkeypatch, uia_mod, "_element_scroll_into_view", fake_scroll)
    patch_package_global(monkeypatch, uia_mod, "_element_set_focus", fake_focus)

    # Fake FindAll vtable path: length=1, get_element returns our leaf.
    def fake_vtable(ptr, size):
        class _Arr:
            def __getitem__(self, idx):
                return ctypes.c_void_p(99)

        return _Arr()

    patch_package_global(monkeypatch, uia_mod, "_com_vtable", fake_vtable)

    call_state = {"findall": 0, "length": 0, "get": 0}

    def fake_winfunc(restype, *argtypes):
        def decorator(fn_ptr):
            def caller(*args):
                # find_all(root, scope, cond, byref(found_ptr))
                if len(args) == 4 and hasattr(args[3], "_obj"):
                    call_state["findall"] += 1
                    args[3]._obj.value = found.value
                    return uia_mod._S_OK
                # get_length(found, byref(length))
                if len(args) == 2 and hasattr(args[1], "_obj"):
                    # length is c_int or pointer to c_int via byref
                    try:
                        args[1]._obj.value = 1
                    except Exception:
                        pass
                    call_state["length"] += 1
                    return uia_mod._S_OK
                # get_element(found, index, byref(elem_ptr))
                if len(args) == 3:
                    call_state["get"] += 1
                    args[2]._obj.value = element.value
                    return uia_mod._S_OK
                return uia_mod._S_OK

            return caller

        return decorator

    monkeypatch.setattr(ctypes, "WINFUNCTYPE", fake_winfunc)

    hit = _bring_uia_named_element_into_view_impl(42, "葉", "1", None)
    assert hit == ((100, 200, 80, 24), "葉", "1", "tree_item")
    assert scroll_calls  # ScrollIntoView attempted
    assert not focus_calls  # not needed when scroll succeeds


def test_bring_uia_named_element_into_view_impl_still_zero_after_scroll(
    monkeypatch,
) -> None:
    """If bbox stays non-positive after scroll/focus, return None."""
    import ctypes

    import src.recorder.uia_probe as uia_mod

    class _FakeOle:
        def CoUninitialize(self) -> None:
            return None

    patch_package_global(
        monkeypatch,
        uia_mod, "_coinitialize_uia", lambda: (_FakeOle(), True)
    )
    automation = ctypes.c_void_p(1)
    root = ctypes.c_void_p(2)
    name_cond = ctypes.c_void_p(3)
    found = ctypes.c_void_p(4)
    element = ctypes.c_void_p(5)
    patch_package_global(
        monkeypatch,
        uia_mod, "_create_uia_automation", lambda: automation
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_element_from_handle", lambda *_a, **_k: root
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_create_name_condition", lambda *_a, **_k: name_cond
    )
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda *_a, **_k: None)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_bounding_xyxy",
        lambda el, *, cached=False: (0, 0, 800, 600) if el is root else None,
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_positive_xywh_from_element", lambda *_a, **_k: None
    )
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_label_parts",
        lambda *_a, **_k: ("葉", "葉", ""),
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_element_control_type", lambda *_a, **_k: 50025
    )
    patch_package_global(
        monkeypatch,
        uia_mod, "_element_scroll_into_view", lambda *_a, **_k: False
    )
    focus_calls: list[object] = []
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_set_focus",
        lambda el: focus_calls.append(el) or True,
    )

    def fake_vtable(ptr, size):
        class _Arr:
            def __getitem__(self, idx):
                return ctypes.c_void_p(99)

        return _Arr()

    patch_package_global(monkeypatch, uia_mod, "_com_vtable", fake_vtable)

    def fake_winfunc(restype, *argtypes):
        def decorator(fn_ptr):
            def caller(*args):
                if len(args) == 4 and hasattr(args[3], "_obj"):
                    args[3]._obj.value = found.value
                    return uia_mod._S_OK
                if len(args) == 2 and hasattr(args[1], "_obj"):
                    try:
                        args[1]._obj.value = 1
                    except Exception:
                        pass
                    return uia_mod._S_OK
                if len(args) == 3:
                    args[2]._obj.value = element.value
                    return uia_mod._S_OK
                return uia_mod._S_OK

            return caller

        return decorator

    monkeypatch.setattr(ctypes, "WINFUNCTYPE", fake_winfunc)

    assert _bring_uia_named_element_into_view_impl(42, "葉", "", None) is None
    assert focus_calls  # SetFocus fallback after scroll miss


def test_control_type_id_from_token_skips_generic_text() -> None:
    assert control_type_id_from_token("text") is None
    assert control_type_id_from_token("") is None
    assert control_type_id_from_token("tree_item") == _UIA_TREEITEM_CONTROL_TYPE_ID
    assert control_type_id_from_token("button") == _UIA_BUTTON_CONTROL_TYPE_ID


def test_snapshot_efp_cover_ignores_pane_inputs_requires_agreeing_text() -> None:
    snap = {
        "window": [0, 0, 400, 300],
        "inputs": [[0, 0, 400, 300]],
        "scrollbars": [],
        "texts": [
            {"bbox": [350, 280, 390, 295], "text": "遠方分頁"},
            {"bbox": [100, 100, 220, 124], "text": "龜速的網域 (3)|1"},
        ],
    }
    # Pane covers (150,110) but only the tree label agrees with EFP.
    assert usable_covering_snapshot_text_labels(snap, (150, 110)) == [
        "龜速的網域 (3)|1"
    ]
    assert snapshot_efp_label_covered(snap, (150, 110), "龜速的網域 (3)|1")
    assert not snapshot_efp_label_covered(snap, (150, 110), "完全不同的標籤")
    # Far tab does not cover cursor; panes alone never cover.
    sparse = {
        "window": [0, 0, 400, 300],
        "inputs": [[0, 0, 400, 300]],
        "texts": [{"bbox": [350, 280, 390, 295], "text": "遠方分頁"}],
    }
    assert usable_covering_snapshot_text_labels(sparse, (150, 110)) == []
    assert not uia_snapshot_covers_efp_at_point(
        sparse,
        (150, 110),
        efp_payload={"name": "龜速的網域 (3)", "value": "1", "bbox": [100, 100, 120, 24]},
    )
    assert not uia_snapshot_has_rich_labels(sparse)


def test_snapshot_uia_screen_refetch_on_efp_cover_miss(monkeypatch) -> None:
    walks: list[tuple[int, tuple[int, int] | None]] = []

    def _impl(hwnd: int, *, cursor_xy=None, budgets=None, cursor_roi_half_px=None):
        del budgets, cursor_roi_half_px
        walks.append((int(hwnd), cursor_xy))
        if len(walks) == 1:
            return {
                "window": [0, 0, 400, 300],
                "inputs": [[0, 0, 400, 300]],
                "scrollbars": [],
                "texts": [{"bbox": [350, 280, 390, 295], "text": "遠方分頁"}],
            }
        return {
            "window": [0, 0, 400, 300],
            "inputs": [[0, 0, 400, 300]],
            "scrollbars": [],
            "texts": [
                {"bbox": [350, 280, 390, 295], "text": "遠方分頁"},
                {
                    "bbox": [100, 100, 220, 124],
                    "text": "龜速的網域 (3)|1",
                    "control_type": "tree_item",
                },
            ],
        }

    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._snapshot_uia_screen_impl",
        _impl,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._element_from_point_name_value_impl",
        lambda x, y: {
            "element_from_point_s": 0.01,
            "name": "龜速的網域 (3)",
            "value": "1",
            "bbox": [100, 100, 120, 24],
            "control_type": "tree_item",
        },
    )

    class _OsStub:
        name = "nt"

    patch_package_global(monkeypatch, "src.recorder.uia_probe.os", _OsStub())
    snap = snapshot_uia_screen(99, cursor_xy=(150, 110))
    assert snap is not None
    assert snap.get("findall_refetch") == 1
    assert snap.get("efp_scan_added") is None
    assert len(walks) == 2
    assert walks[0][1] == (150, 110)
    assert walks[1][1] == (150, 110)
    assert any(
        str(row.get("text") or "") == "龜速的網域 (3)|1"
        for row in snap.get("texts") or []
    )


def test_snapshot_uia_screen_refetch_miss_stays_without_efp_scan(monkeypatch) -> None:
    """Uncovered EFP after refetch does not invent FindAll texts via EFP scan."""
    walks: list[tuple[int, tuple[int, int] | None]] = []

    def _impl(hwnd: int, *, cursor_xy=None, budgets=None, cursor_roi_half_px=None):
        del budgets, cursor_roi_half_px
        walks.append((int(hwnd), cursor_xy))
        return {
            "window": [0, 0, 400, 300],
            "inputs": [[0, 0, 400, 300]],
            "scrollbars": [],
            "texts": [{"bbox": [350, 280, 390, 295], "text": "遠方分頁"}],
        }

    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._snapshot_uia_screen_impl",
        _impl,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._element_from_point_name_value_impl",
        lambda x, y: {
            "element_from_point_s": 0.01,
            "name": "龜速的網域 (3)",
            "value": "1",
            "bbox": [100, 100, 120, 24],
            "control_type": "tree_item",
        },
    )

    class _OsStub:
        name = "nt"

    patch_package_global(monkeypatch, "src.recorder.uia_probe.os", _OsStub())
    snap = snapshot_uia_screen(99, cursor_xy=(150, 110))
    assert snap is not None
    assert snap.get("findall_refetch") == 1
    assert len(walks) == 2
    labels = {str(row.get("text") or "") for row in snap.get("texts") or []}
    assert "龜速的網域 (3)|1" not in labels
    assert snap.get("efp_scan_added") is None


def test_snapshot_uia_screen_keeps_expanded_labeled_control_types(monkeypatch) -> None:
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.enumerate_edit_document_scrollbar_screen",
        lambda hwnd, **_kwargs: (
            [],
            [],
            [
                ((10, 20, 30, 40), "面板設定|TopTab|Setting", "tab_item"),
                ((50, 60, 70, 80), "自訂葉", "custom"),
                ((1, 2, 3, 4), "", "custom"),  # unnamed Custom dropped by snapshot
            ],
            [],
        ),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._window_screen_xywh",
        lambda hwnd: (0, 0, 100, 100),
    )

    class _OsStub:
        name = "nt"

    patch_package_global(monkeypatch, "src.recorder.uia_probe.os", _OsStub())
    snap = snapshot_uia_screen(123)
    assert snap is not None
    assert snap["texts"] == [
        {
            "bbox": [10, 20, 30, 40],
            "text": "面板設定|TopTab|Setting",
            "control_type": "tab_item",
        },
        {
            "bbox": [50, 60, 70, 80],
            "text": "自訂葉",
            "control_type": "custom",
        },
    ]
    assert isinstance(snap.get("findall_s"), float)
    assert snap["findall_s"] >= 0.0
    assert isinstance(snap.get("findall_count"), int)


def test_uia_hr_is_retryable_for_transient_com_codes() -> None:
    from src.recorder.uia_probe import (
        _RPC_E_CALL_REJECTED,
        _RPC_E_CANTCALLOUT_ININPUTSYNCCALL,
        _RPC_E_SERVERCALL_RETRYLATER,
        _S_OK,
        _uia_hr_is_retryable,
    )

    assert _uia_hr_is_retryable(_RPC_E_CANTCALLOUT_ININPUTSYNCCALL)
    assert _uia_hr_is_retryable(_RPC_E_SERVERCALL_RETRYLATER)
    assert _uia_hr_is_retryable(_RPC_E_CALL_REJECTED)
    # Signed 32-bit HRESULT form (ctypes often returns this).
    signed = _RPC_E_CANTCALLOUT_ININPUTSYNCCALL - (1 << 32)
    assert signed < 0
    assert _uia_hr_is_retryable(signed)
    assert not _uia_hr_is_retryable(_S_OK)
    assert not _uia_hr_is_retryable(0x80004005)  # E_FAIL


def test_call_element_from_point_with_retry_recovers_after_cantcallout() -> None:
    from src.recorder.uia_probe import (
        _RPC_E_CANTCALLOUT_ININPUTSYNCCALL,
        _S_OK,
        _call_element_from_point_with_retry,
    )

    sleeps: list[float] = []
    calls = {"n": 0}

    def _call() -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            return _RPC_E_CANTCALLOUT_ININPUTSYNCCALL
        return _S_OK

    hr = _call_element_from_point_with_retry(
        _call,
        sleep=sleeps.append,
    )
    assert hr == _S_OK
    assert calls["n"] == 2
    assert sleeps == [0.02]


def test_call_element_from_point_with_retry_gives_up_after_max_attempts() -> None:
    from src.recorder.uia_probe import (
        _RPC_E_SERVERCALL_RETRYLATER,
        _call_element_from_point_with_retry,
    )

    sleeps: list[float] = []
    calls = {"n": 0}

    def _call() -> int:
        calls["n"] += 1
        return _RPC_E_SERVERCALL_RETRYLATER

    hr = _call_element_from_point_with_retry(
        _call,
        max_attempts=3,
        delay_s=0.01,
        sleep=sleeps.append,
    )
    assert hr == _RPC_E_SERVERCALL_RETRYLATER
    assert calls["n"] == 3
    assert sleeps == [0.01, 0.01]


def test_call_element_from_point_with_retry_skips_non_retryable() -> None:
    from src.recorder.uia_probe import _call_element_from_point_with_retry

    calls = {"n": 0}

    def _call() -> int:
        calls["n"] += 1
        return 0x80004005  # E_FAIL

    hr = _call_element_from_point_with_retry(_call, sleep=lambda _s: None)
    assert hr == 0x80004005
    assert calls["n"] == 1


def test_element_from_point_name_value_extracts_raw_strings(monkeypatch) -> None:
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._element_from_point_name_value_impl",
        lambda x, y: {
            "element_from_point_s": 0.01,
            "name": "展開",
            "value": "1",
            "bbox": [10, 20, 30, 40],
            "control_type": "button",
            "parents": [
                {
                    "control_type": "tool_bar",
                    "name": "功能區",
                    "automation_id": "Ribbon",
                },
                {"control_type": "window", "name": "App"},
            ],
        },
    )
    payload = element_from_point_name_value(100, 200)
    assert payload["name"] == "展開"
    assert payload["value"] == "1"
    assert payload["bbox"] == [10, 20, 30, 40]
    assert payload["control_type"] == "button"
    assert payload["parents"][0]["name"] == "功能區"
    assert payload["parents"][1]["control_type"] == "window"
    assert isinstance(payload["element_from_point_s"], float)
    assert payload["element_from_point_s"] >= 0.0


def test_element_from_point_name_value_keeps_timing_when_empty(monkeypatch) -> None:
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._element_from_point_name_value_impl",
        lambda x, y: {"element_from_point_s": 0.02},
    )
    payload = element_from_point_name_value(1, 2)
    assert "name" not in payload
    assert "value" not in payload
    assert "bbox" not in payload
    assert "control_type" not in payload
    assert "parents" not in payload
    assert isinstance(payload["element_from_point_s"], float)
    assert payload["element_from_point_s"] >= 0.0


def test_parent_signature_usable_and_agree() -> None:
    from src.recorder.uia_probe import (
        _normalize_parent_signature,
        _normalize_parents_chain,
        efp_scrollbar_parent_bbox_xywh,
        format_parents_chain_compact,
        is_uia_desktop_root_name,
        is_uia_desktop_root_parent,
        parent_signature_usable,
        parent_signatures_agree,
        parents_chains_agree,
    )

    assert not parent_signature_usable({})
    assert not parent_signature_usable({"control_type": "pane"})
    assert parent_signature_usable({"control_type": "tree", "name": "導覽"})
    # automation_id alone is not a gate key (kept for LED/debug only).
    assert not parent_signature_usable({"automation_id": "ProperTreeHost"})
    assert parent_signature_usable({"control_type": "tree", "automation_id": "ProperTreeHost"})
    assert parent_signatures_agree(
        {"control_type": "tree", "name": "導覽"},
        {"control_type": "tree", "name": "導覽"},
    )
    assert not parent_signatures_agree(
        {"control_type": "tree", "name": "導覽"},
        {"control_type": "tool_bar", "name": "位址列"},
    )
    # Positional AutomationId drift must not veto a name+type match.
    assert parent_signatures_agree(
        {
            "control_type": "list_item",
            "name": "活頁簿1.xlsx",
            "automation_id": "34",
        },
        {
            "control_type": "list_item",
            "name": "活頁簿1.xlsx",
            "automation_id": "33",
        },
    )
    # Absent/weak recorded parent never vetoes.
    assert parent_signatures_agree({}, {"control_type": "tool_bar"})
    assert parent_signatures_agree(
        {"automation_id": "ProperTreeHost"},
        {"control_type": "tool_bar"},
    )

    recorded = [
        {"control_type": "tree_item", "name": "清單 row 1"},
        {"control_type": "pane"},
        {"control_type": "tree", "automation_id": "tree_Control"},
        {"control_type": "window", "name": "電腦資產"},
    ]
    live_ok = [
        {"control_type": "tree_item", "name": "清單 row 1"},
        {"control_type": "pane"},
        {"control_type": "tree", "automation_id": "tree_Control"},
        {"control_type": "window", "name": "電腦資產"},
    ]
    live_bad = [
        {"control_type": "tree_item", "name": "清單 row 2"},
        {"control_type": "tree", "automation_id": "tree_Control"},
    ]
    assert parents_chains_agree(recorded, live_ok)
    assert not parents_chains_agree(recorded, live_bad)
    assert parents_chains_agree([], live_ok)
    assert format_parents_chain_compact(recorded) == "清單 row 1"

    # Normalizers keep parent bbox (landmark ranking); keep_bbox=False (compiled
    # tool calls) keeps it for ScrollBar parents only.
    with_bbox = _normalize_parent_signature(
        {
            "control_type": "scrollbar",
            "name": "Vertical scrollbar",
            "bbox": [1735, 454, 15, 384],
        }
    )
    assert with_bbox["bbox"] == [1735, 454, 15, 384]
    group_raw = {"control_type": "group", "name": "Data Area", "bbox": [1, 2, 3, 4]}
    assert _normalize_parent_signature(group_raw)["bbox"] == [1, 2, 3, 4]
    assert _normalize_parent_signature(group_raw, keep_bbox=False).get("bbox") is None
    assert _normalize_parent_signature({"bbox": [1, 2, 3, 4]}) == {}
    assert _normalize_parents_chain([group_raw], keep_bbox=False) == [
        {"control_type": "group", "name": "Data Area"}
    ]
    assert parents_chains_agree(
        [{"control_type": "group", "name": "Data Area"}],
        [group_raw],
    )
    assert efp_scrollbar_parent_bbox_xywh(
        {
            "parents": _normalize_parents_chain(
                [
                    {
                        "control_type": "scrollbar",
                        "name": "Vertical scrollbar",
                        "bbox": [1735, 454, 15, 384],
                    }
                ]
            )
        }
    ) == (1735, 454, 15, 384)
    # Bbox drift must not veto parent soft-agree (identity keys only).
    assert parent_signatures_agree(
        with_bbox,
        {"control_type": "scrollbar", "name": "Vertical scrollbar"},
    )

    assert is_uia_desktop_root_name("桌面")
    assert is_uia_desktop_root_name("桌面 1")
    assert is_uia_desktop_root_name("Desktop")
    assert is_uia_desktop_root_name("Desktop 2")
    assert not is_uia_desktop_root_name("WinMaster7 Console")
    assert not is_uia_desktop_root_name("")
    assert not is_uia_desktop_root_name(None)
    assert is_uia_desktop_root_parent(
        {"control_type": "input", "name": "桌面 1"}
    )
    assert is_uia_desktop_root_parent({"name": "Desktop 1"})
    assert is_uia_desktop_root_parent({"name": "Desktop"})
    assert not is_uia_desktop_root_parent(
        {"control_type": "input", "name": "活頁簿1 - Excel"}
    )
    assert not is_uia_desktop_root_parent({"control_type": "input"})

    # Live climb often stops at the top-level window; missing Desktop root OK.
    recorded_excel = [
        {"control_type": "data_grid", "name": "格線", "automation_id": "Grid"},
        {"control_type": "input", "name": "工作表 工作表1", "automation_id": "工作表1"},
        {"control_type": "input", "name": "活頁簿1", "automation_id": "活頁簿1"},
        {"control_type": "input"},
        {"name": "活頁簿1 - Excel"},
        {"control_type": "input", "name": "桌面 1"},
    ]
    live_through_window = [
        {"control_type": "data_grid", "name": "格線", "automation_id": "Grid"},
        {"control_type": "input", "name": "工作表 工作表1", "automation_id": "工作表1"},
        {"control_type": "input", "name": "活頁簿1", "automation_id": "活頁簿1"},
        {"control_type": "input"},
        {"name": "活頁簿1 - Excel"},
    ]
    assert parents_chains_agree(recorded_excel, live_through_window)
    assert parents_chains_agree(
        recorded_excel[:-1]
        + [{"control_type": "input", "name": "Desktop 1"}],
        live_through_window,
    )
    # Live prefix that stops before the window title still agrees.
    live_before_window = live_through_window[:-1]
    assert parents_chains_agree(recorded_excel, live_before_window)

    # Excel Backstage climb often stops after the first named group.
    recorded_browse = [
        {"control_type": "group"},
        {"name": "儲存功能"},
        {"control_type": "pane"},
        {
            "control_type": "group",
            "name": "儲存功能",
            "automation_id": "SaveGroup",
        },
        {"control_type": "group", "name": "另存新檔"},
    ]
    live_browse = [
        {"control_type": "group"},
        {"name": "儲存功能"},
    ]
    assert parents_chains_agree(recorded_browse, live_browse)
    assert not parents_chains_agree(
        recorded_browse,
        [{"control_type": "group"}, {"name": "其他功能"}],
    )
    assert not parents_chains_agree(recorded_browse, [])


def test_merge_nested_element_boxes_keeps_larger() -> None:
    outer = (612, 874, 21, 18)
    inner = (615, 876, 14, 14)
    assert merge_nested_element_boxes([inner, outer]) == [outer]


def test_merge_nested_element_boxes_keeps_side_by_side() -> None:
    left = (10, 10, 16, 16)
    right = (40, 10, 16, 16)
    assert sorted(merge_nested_element_boxes([left, right])) == sorted([left, right])


def test_is_oversized_uia_rect_near_full_window() -> None:
    window = (0, 0, 1000, 800)
    assert is_oversized_uia_rect((10, 10, 950, 750), window) is True
    assert is_oversized_uia_rect((100, 100, 200, 40), window) is False
    assert is_oversized_uia_rect((0, 0, 0, 10), window) is True


def test_filter_uia_input_rects_drops_oversized_and_out_of_roi() -> None:
    window = (100, 50, 400, 300)  # screen xywh
    screen_boxes = [
        (120, 80, 300, 120),  # good field
        (100, 50, 500, 350),  # near-window oversized
        (600, 80, 700, 120),  # outside ocr_roi after convert
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(100, 50),
        image_w=500,
        image_h=400,
        ocr_roi=(0, 0, 250, 200),
        ocr_roi_pad=0,
    )
    assert boxes == [(20, 30, 180, 40)]


def test_filter_uia_input_rects_drops_tall_containers_keeps_wide_thin() -> None:
    window = (0, 0, 1400, 900)
    screen_boxes = [
        (100, 100, 300, 128),  # normal field
        (20, 200, 1368, 221),  # wide thin single-line (keep)
        (20, 50, 1368, 500),  # tall wide container (~36% area, w/h frac)
        (10, 10, 1560, 820),  # huge area container (>=0.4)
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1400,
        image_h=900,
        drop_container_inputs=True,
    )
    assert (100, 100, 200, 28) in boxes
    assert (20, 200, 1348, 21) in boxes
    assert all(box[3] < 100 or box[2] < 900 for box in boxes)
    scrollbars = filter_uia_scrollbar_rects(
        [(1380, 20, 1396, 870)],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1400,
        image_h=900,
        drop_container_inputs=True,
    )
    assert scrollbars == [(1380, 20, 16, 850)]


def test_compose_uia_input_landmark_label_keeps_embedded_automation_id() -> None:
    assert (
        compose_uia_input_landmark_label("傳真號碼|Textbox|txt_Fax", "txt_Fax")
        == "傳真號碼|Textbox|txt_Fax"
    )
    assert compose_uia_input_landmark_label("傳真號碼", "txt_Fax") == "傳真號碼|txt_Fax"
    assert compose_uia_input_landmark_label("", "txt_Fax") == "txt_Fax"


def test_uia_snapshot_image_local_keeps_input_labels() -> None:
    inputs, scrollbars, texts = uia_snapshot_image_local(
        {
            "window": [0, 0, 800, 600],
            "inputs": [[100, 200, 300, 230], [10, 10, 700, 500]],
            "input_labels": ["傳真號碼|txt_Fax", ""],
            "scrollbars": [],
            "texts": [],
        },
        monitor_offset=(0, 0),
        image_w=800,
        image_h=600,
    )
    assert scrollbars is None
    assert texts == []
    assert inputs is not None
    # Tall container dropped; labeled fax field kept as labeled row.
    assert len(inputs) == 1
    box, label, _ct = inputs[0]
    assert box == (100, 200, 200, 30)
    assert label == "傳真號碼|txt_Fax"
    assert is_uia_input_container_rect((10, 10, 690, 490), (0, 0, 800, 600)) is True


def test_filter_uia_input_rects_drops_edge_sliver_from_wrong_monitor() -> None:
    """Off-monitor boxes with no true intersection must not become targets."""
    window = (1912, -9, 1936, 1048)  # maximized on secondary, left overlaps primary
    # Real control on secondary; no overlap with primary (0..1920).
    screen_boxes = [
        (2100, 300, 2250, 330),
        (100, 200, 220, 240),  # fully on primary — keep
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert boxes == [(100, 200, 120, 40)]


def test_filter_uia_input_rects_drops_fully_off_and_intersects_partial() -> None:
    from src.recorder.uia_probe import filter_uia_labeled_text_rects

    window = (0, 0, 1920, 1080)
    boxes = filter_uia_input_rects(
        [
            (-500, 300, -350, 330),  # fully off left
            (100, -400, 250, -370),  # fully off top
            (2100, 300, 2102, 330),  # tiny fully off right
            (-50, 300, 100, 330),  # partial left → true intersect
        ],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert boxes == [(0, 300, 100, 30)]

    labeled = filter_uia_labeled_text_rects(
        [
            ((-500, 300, -350, 330), "A", "text"),
            ((-500, 300, -350, 330), "B", "text"),
            ((100, 200, 220, 240), "Keep", "text"),
        ],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert [(box, label) for box, label, _ct in labeled] == [
        ((100, 200, 120, 40), "Keep")
    ]


def test_is_clipped_uia_sliver_keeps_uncropped_small_box() -> None:
    from src.recorder.uia_probe import _is_clipped_uia_sliver

    assert (
        _is_clipped_uia_sliver(orig_w=2, orig_h=16, clipped_w=2, clipped_h=16) is False
    )
    assert (
        _is_clipped_uia_sliver(orig_w=100, orig_h=20, clipped_w=1, clipped_h=20) is True
    )
    assert (
        _is_clipped_uia_sliver(orig_w=100, orig_h=20, clipped_w=40, clipped_h=20) is True
    )


def test_hough_path_still_drops_inputs_overlapping_h_scrollbar() -> None:
    """Hough/YOLO merge still drops boxes that overlap horizontal scrollbars."""
    from cua_mcp.input_box_rectangles import (
        _drop_xywh_boxes_overlapping_horizontal_scrollbars,
    )

    inputs = [(10, 70, 180, 25), (10, 10, 80, 30)]
    h_scrollbars = [(0, 80, 200, 15)]
    kept = _drop_xywh_boxes_overlapping_horizontal_scrollbars(inputs, h_scrollbars)
    assert kept == [(10, 10, 80, 30)]


def test_uia_label_prefer_value_over_name() -> None:
    assert uia_label_prefer_value("  val  ", "name") == "val"
    assert uia_label_prefer_value("", "  name  ") == "name"
    assert uia_label_prefer_value("   ", "name") == "name"
    assert uia_label_prefer_value("", "") == ""


def test_uia_label_combine_name_value() -> None:
    assert uia_label_combine_name_value("龜速的網域", "1") == "龜速的網域|1"
    assert uia_label_combine_name_value("  name  ", "  val  ") == "name|val"
    assert uia_label_combine_name_value("same", "same") == "same"
    assert uia_label_combine_name_value("name", "") == "name"
    assert uia_label_combine_name_value("", "val") == "val"
    assert uia_label_combine_name_value("", "") == ""
    assert uia_label_combine_name_value("Excel - 已釘選", "1") == "Excel|1"
    # Chrome hyperlink: Name is usable, Value is a URL -> keep Name only.
    assert (
        uia_label_combine_name_value(
            "第 5 頁",
            "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&start=40",
        )
        == "第 5 頁"
    )
    # URL-only (no usable Name) still returns the URL so the landmark gate rejects it.
    assert (
        uia_label_combine_name_value("", "https://www.google.com/search?q=test")
        == "https://www.google.com/search?q=test"
    )


def test_efp_payload_opens_uia_hub_for_hyperlink_with_url_value() -> None:
    payload = {
        "name": "第 5 頁",
        "value": "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&start=40&sa=N",
        "bbox": [2504, 773, 27, 76],
        "control_type": "hyperlink",
    }
    assert efp_payload_opens_uia_hub(payload) is True


def test_efp_payload_opens_uia_hub_allows_document_with_efp_host() -> None:
    payload = {
        "name": "文件1",
        "value": "",
        "bbox": [1920, 213, 1383, 791],
        "control_type": "document",
        "efp_host": {
            "name": "文件1",
            "control_type": "document",
            "bbox": [1920, 213, 1383, 791],
        },
    }
    assert efp_payload_opens_uia_hub(payload) is True


def test_efp_payload_opens_uia_hub_still_rejects_group_with_efp_host() -> None:
    payload = {
        "name": "Scrolling Region",
        "value": "",
        "bbox": [100, 100, 800, 600],
        "control_type": "group",
        "efp_host": {
            "name": "Scrolling Region",
            "control_type": "group",
            "bbox": [100, 100, 800, 600],
        },
    }
    assert efp_payload_opens_uia_hub(payload) is False


def test_split_uia_name_value_label() -> None:
    assert split_uia_name_value_label("龜速的網域 (3)|1") == ("龜速的網域 (3)", "1")
    assert split_uia_name_value_label("龜速的網域 (3)") == ("龜速的網域 (3)", "")
    assert split_uia_name_value_label("電腦資產|LeftMenu|Asset_PC") == (
        "電腦資產",
        "LeftMenu|Asset_PC",
    )
    assert split_uia_name_value_label("") == ("", "")
    assert split_uia_name_value_label(None) == ("", "")
    assert split_uia_name_value_label("Excel - 已釘選|1") == ("Excel", "1")
    combined = uia_label_combine_name_value("龜速的網域", "1")
    assert split_uia_name_value_label(combined) == ("龜速的網域", "1")
    combined_pipe_value = uia_label_combine_name_value(
        "電腦資產", "LeftMenu|Asset_PC"
    )
    assert split_uia_name_value_label(combined_pipe_value) == (
        "電腦資產",
        "LeftMenu|Asset_PC",
    )


def test_resolve_usable_uia_probe_label_combines_name_and_value() -> None:
    from src.recorder.uia_probe import resolve_usable_uia_probe_label

    assert (
        resolve_usable_uia_probe_label(preferred="1", name="自訂勾選", value="1")
        == "自訂勾選|1"
    )
    assert resolve_usable_uia_probe_label(preferred="1", name="1", value="") == "1"
    assert resolve_usable_uia_probe_label(preferred="False", name="", value="False") == (
        "False"
    )
    assert (
        resolve_usable_uia_probe_label(
            preferred="1", name="龜速的網域", value="1"
        )
        == "龜速的網域|1"
    )
    assert resolve_usable_uia_probe_label(preferred="", name="", value="") == ""


def test_canonicalize_uia_shell_status_label_strips_taskbar_tails() -> None:
    assert canonicalize_uia_shell_status_label("Excel - 已釘選") == "Excel"
    assert (
        canonicalize_uia_shell_status_label("Cursor - 2 個執行中視窗") == "Cursor"
    )
    assert (
        canonicalize_uia_shell_status_label(
            "Google Chrome - 1 個執行中視窗 - 已釘選"
        )
        == "Google Chrome"
    )
    assert (
        canonicalize_uia_shell_status_label("日月晶耀 - 晶鑰系統 - 已釘選")
        == "日月晶耀 - 晶鑰系統"
    )
    assert canonicalize_uia_shell_status_label("文件 (已釘選)") == "文件"
    assert (
        canonicalize_uia_shell_status_label("Chrome - 3 running windows")
        == "Chrome"
    )
    assert canonicalize_uia_shell_status_label("Notes - Pinned") == "Notes"
    assert canonicalize_uia_shell_status_label("Excel") == "Excel"
    assert uia_shell_status_names_agree(
        "Outlook - 1 個執行中視窗 - 已釘選",
        "Outlook - 已釘選",
    )
    assert uia_shell_status_names_agree("Outlook", "Outlook - 已釘選")
    assert not uia_shell_status_names_agree(
        "Chrome - 已釘選",
        "Outlook - 已釘選",
    )
    assert not uia_shell_status_names_agree("已釘選", "Outlook - 已釘選")
    assert uia_label_prefer_value("Excel - 已釘選", "name") == "Excel"
    assert is_usable_uia_landmark_label("Excel - 已釘選") is True
    assert is_usable_uia_landmark_label("（已釘選）") is False
    from src.recorder.uia_probe import is_weak_efp_hub_label

    assert is_weak_efp_hub_label("CoreInput") is True
    assert is_weak_efp_hub_label("Windows.UI.Core.CoreWindow") is True
    assert is_weak_efp_hub_label("Launch 檔案總管") is False
    assert is_weak_efp_hub_label("下載 (已釘選)") is False


def test_canonicalize_keeps_dash_only_placeholder_labels() -> None:
    """Combo placeholder ``---`` is a real Name, not a shell-status tail."""
    from src.recorder.uia_probe import is_weak_efp_hub_label

    assert canonicalize_uia_shell_status_label("---") == "---"
    assert canonicalize_uia_shell_status_label("--") == "--"
    assert canonicalize_uia_shell_status_label("Excel -") == "Excel"
    assert canonicalize_uia_shell_status_label("--- - 已釘選") == "---"
    assert is_usable_uia_landmark_label("---") is True
    assert is_weak_efp_hub_label("---") is False
    payload = {
        "name": "---",
        "value": "",
        "bbox": [291, 95, 266, 12],
        "control_type": "list_item",
    }
    assert efp_payload_is_usable_labeled_leaf(payload) is True
    assert efp_payload_opens_uia_hub(payload) is True


def test_uia_snapshot_image_local_strips_shell_status_from_old_texts() -> None:
    from src.recorder.uia_probe import uia_snapshot_image_local

    _inputs, _scrollbars, texts = uia_snapshot_image_local(
        {
            "window": [0, 0, 200, 100],
            "inputs": [],
            "scrollbars": [],
            "texts": [
                {
                    "bbox": [10, 10, 80, 30],
                    "text": "Google Chrome - 1 個執行中視窗 - 已釘選",
                    "control_type": "button",
                }
            ],
        },
        monitor_offset=(0, 0),
        image_w=200,
        image_h=100,
    )
    assert texts == [((10, 10, 70, 20), "Google Chrome", "button")]


def test_match_scrollbar_thumb_center_picks_aligned_shorter_thumb() -> None:
    from src.recorder.uia_probe import match_scrollbar_thumb_center

    # Vertical bar at x=900; live thumb mid-track.
    bar = (900, 160, 16, 840)
    thumb = (900, 400, 916, 520)
    wrong_column = (200, 400, 216, 520)
    too_tall = (900, 160, 916, 1000)
    center = match_scrollbar_thumb_center(bar, [wrong_column, too_tall, thumb])
    assert center == (908, 460)


def test_match_scrollbar_thumb_center_rejects_edge_clip_only() -> None:
    from src.recorder.uia_probe import match_scrollbar_thumb_center

    bar = (900, 160, 16, 840)
    # Only clips the right edge of the bar column.
    clipped = (910, 400, 940, 520)
    assert match_scrollbar_thumb_center(bar, [clipped]) is None


def test_scrollbar_thumb_unions_same_line_arrow_buttons() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    up = (900, 160, 916, 176)
    down = (898, 980, 918, 996)
    other_column = (200, 160, 216, 176)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [up, down, other_column])
    assert rects == [(898, 160, 918, 996)]
    assert used == [0, 1]


def test_scrollbar_thumb_alone_is_a_scrollbar() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [])
    assert rects == [thumb]
    assert used == []


def test_scrollbar_thumb_ignores_button_that_only_clips_the_edge() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    clipped = (910, 160, 940, 176)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [clipped])
    assert rects == [thumb]
    assert used == []


def test_scrollbar_thumbs_keep_separate_columns() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    left_thumb = (100, 400, 116, 520)
    right_thumb = (400, 400, 416, 520)
    left_up = (100, 160, 116, 176)
    right_down = (400, 800, 416, 816)
    rects, used = compose_scrollbar_screen_rects(
        [],
        [left_thumb, right_thumb],
        [left_up, right_down],
    )
    assert rects == [(100, 160, 116, 520), (400, 400, 416, 816)]
    assert used == [0, 1]


def test_scrollbar_thumb_inside_control_is_not_added_again() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    control = (890, 150, 920, 1000)
    thumb = (900, 400, 916, 520)
    up = (900, 160, 916, 176)
    down = (900, 980, 916, 996)
    rects, used = compose_scrollbar_screen_rects([control], [thumb], [up, down])
    assert rects == [control]
    assert used == [0, 1]


def test_scrollbar_thumb_inside_huge_control_is_kept() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    window_sized = (0, 0, 800, 900)
    thumb = (780, 400, 796, 520)
    rects, used = compose_scrollbar_screen_rects([window_sized], [thumb], [])
    assert rects == [window_sized, thumb]
    assert used == []


def test_winforms_position_thumb_unions_line_up_down_by_name_gates() -> None:
    """Name gates accept Position + Line up/down; compose unions same column."""
    from src.recorder.uia_probe import (
        compose_scrollbar_screen_rects,
        is_uia_scrollbar_line_button_part,
        is_uia_scrollbar_thumb_part,
    )

    assert is_uia_scrollbar_thumb_part(name="Position")
    assert is_uia_scrollbar_thumb_part(automation_id="ScrollbarThumb")
    assert not is_uia_scrollbar_thumb_part(name="", automation_id="")
    assert not is_uia_scrollbar_thumb_part(name="Slider", automation_id="")
    assert is_uia_scrollbar_line_button_part(name="Line up")
    assert is_uia_scrollbar_line_button_part(name="Line down")
    assert is_uia_scrollbar_line_button_part(name="Page down")
    assert is_uia_scrollbar_line_button_part(name="Column left")
    assert is_uia_scrollbar_line_button_part(automation_id="UpButton")
    assert not is_uia_scrollbar_line_button_part(name="Next")

    # Geometry from recording_20261113_062457 thumb + ends (screen xyxy).
    thumb = (2289, 162, 2312, 413)  # Position bbox xywh → xyxy
    line_up = (2289, 137, 2312, 163)
    line_down = (2289, 579, 2312, 605)
    page_down = (2289, 413, 2312, 580)
    other_column = (278, 71, 301, 97)
    rects, used = compose_scrollbar_screen_rects(
        [],
        [thumb],
        [line_up, line_down, page_down, other_column],
    )
    assert rects == [(2289, 137, 2312, 605)]
    assert used == [0, 1, 2]


def test_line_up_without_thumb_does_not_create_scrollbar() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    line_up = (2289, 137, 2312, 163)
    line_down = (2289, 579, 2312, 605)
    rects, used = compose_scrollbar_screen_rects([], [], [line_up, line_down])
    assert rects == []
    assert used == []


def test_labeled_text_control_types_include_interactive_items() -> None:
    from src.recorder import uia_probe as uia

    assert uia._UIA_BUTTON_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_MENUITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_TREEITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    # DataItem stays out of FindAll (Excel cell blow-up); EFP names cells.
    assert uia._UIA_DATAITEM_CONTROL_TYPE_ID not in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia.UIA_CONTROL_TYPE_SUFFIX["data_item"] == "資料項目"
    assert uia._UIA_LISTITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_TEXT_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_HYPERLINK_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES


def test_efp_payload_is_usable_data_item() -> None:
    from src.recorder.uia_probe import efp_payload_is_usable_data_item

    assert efp_payload_is_usable_data_item(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "G8", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "Position", "control_type": "data_item", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "CoreInput", "control_type": "data_item", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "G8", "control_type": "data_item"}
    )


def test_efp_payload_is_usable_labeled_leaf() -> None:
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "[檔案] 索引標籤",
            "value": "",
            "control_type": "button",
            "bbox": [40, 10, 60, 24],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "Home",
            "value": "",
            "control_type": "tab_item",
            "bbox": [100, 10, 48, 22],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "龜速的網域 (3)",
            "value": "1",
            "control_type": "tree_item",
            "bbox": [228, 108, 125, 24],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "龜速的網域 (3)",
            "value": "1",
            "bbox": [228, 108, 125, 24],
        }
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "Position", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "CoreInput", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "檔案", "control_type": "pane", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "檔案", "control_type": "button"}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "Position", "value": "50", "bbox": [1, 1, 10, 10]}
    )


def test_is_input_host_control_type() -> None:
    assert is_input_host_control_type("input")
    assert is_input_host_control_type("combo_box")
    assert is_input_host_control_type("INPUT")
    assert not is_input_host_control_type("list_item")
    assert not is_input_host_control_type(None)


def test_efp_payload_is_combo_list_part() -> None:
    assert efp_payload_is_combo_list_part(
        {
            "control_type": "list_item",
            "name": "Option A",
            "parents": [
                {"control_type": "list", "name": "Items"},
                {"control_type": "combo_box", "name": "City"},
            ],
        }
    )
    assert efp_payload_is_combo_list_part(
        {
            "control_type": "list",
            "parents": [{"control_type": "combo_box"}],
        }
    )
    assert not efp_payload_is_combo_list_part(
        {
            "control_type": "list_item",
            "parents": [{"control_type": "list"}, {"control_type": "input"}],
        }
    )
    assert not efp_payload_is_combo_list_part(
        {"control_type": "button", "parents": [{"control_type": "combo_box"}]}
    )
    assert not efp_payload_is_combo_list_part(None)


def test_efp_payload_is_scrollbar_part() -> None:
    assert efp_payload_is_scrollbar_part(
        {"name": "位置", "control_type": "thumb", "bbox": [1423, 145, 17, 695]}
    )
    assert efp_payload_is_scrollbar_part({"control_type": "scrollbar"})
    assert efp_payload_is_scrollbar_part(
        {
            "name": "位置",
            "parents": [{"name": "垂直", "automation_id": "VerticalScrollBar"}],
        }
    )
    assert efp_payload_is_scrollbar_part(
        {
            "name": "thumb",
            "parents": [{"control_type": "scrollbar", "name": "垂直"}],
        }
    )
    assert efp_payload_is_scrollbar_part(
        {"parents": [{"automation_id": "HorizontalScrollBar"}]}
    )
    # Localized Name alone is not structural.
    assert not efp_payload_is_scrollbar_part({"name": "位置", "bbox": [1, 1, 10, 10]})
    assert not efp_payload_is_scrollbar_part(
        {"name": "關閉", "control_type": "button"}
    )
    assert not efp_payload_is_scrollbar_part(None)
    # Excel cell under Grid/格線 (DataGrid=50028): parent must not count as scrollbar.
    assert (
        control_type_token_from_id(_UIA_DATAGRID_CONTROL_TYPE_ID) == "data_grid"
    )
    assert not efp_payload_is_scrollbar_part(
        {
            "name": "I9",
            "control_type": "data_item",
            "bbox": [2525, 495, 72, 22],
            "parents": [
                {
                    "control_type": "data_grid",
                    "name": "格線",
                    "automation_id": "Grid",
                }
            ],
        }
    )


def test_efp_payload_opens_uia_hub() -> None:
    assert efp_payload_opens_uia_hub(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    # Structural Explorer thumb (event_020 shape).
    assert efp_payload_opens_uia_hub(
        {
            "name": "位置",
            "value": "",
            "control_type": "thumb",
            "bbox": [1423, 145, 17, 695],
            "parents": [{"name": "垂直", "automation_id": "VerticalScrollBar"}],
        }
    )
    assert efp_payload_opens_uia_hub(
        {
            "control_type": "thumb",
            "bbox": [1900, 400, 17, 200],
        }
    )
    assert efp_payload_opens_uia_hub(
        {
            "name": "x",
            "bbox": [1, 1, 10, 10],
            "parents": [{"automation_id": "VerticalScrollBar"}],
        }
    )
    # Legacy WinForms Name=Position without typed leaf/parents.
    assert efp_payload_opens_uia_hub(
        {"name": "Position", "value": "", "bbox": [1900, 400, 17, 200]}
    )
    assert efp_payload_opens_uia_hub(
        {"name": "Position", "value": "50", "bbox": [1, 1, 10, 10]}
    )
    # Usable input Name|Value (event_021 shape).
    assert efp_payload_opens_uia_hub(
        {
            "name": "名稱",
            "value": "活頁簿2.xlsx",
            "control_type": "input",
            "bbox": [375, 981, 462, 21],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "CoreInput", "control_type": "input", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "CoreInput", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    # Explorer Items View List host must not open hub (forces child drill).
    items_view_list = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
    }
    assert efp_payload_is_child_hosting_container(items_view_list)
    assert not efp_payload_opens_uia_hub(items_view_list)
    assert not efp_payload_is_usable_labeled_leaf(items_view_list)
    # After failed point-child promote, recording stamps efp_host so empty
    # background clicks can reopen the Items View list as the UIA hub.
    assert efp_payload_opens_uia_hub(
        {
            **items_view_list,
            "efp_host": {
                "name": "項目檢視",
                "value": "",
                "control_type": "list",
                "bbox": [339, 128, 1101, 876],
            },
        }
    )
    # Syncfusion/grid ``group`` hosts must NOT reopen after a failed drill —
    # ``Scrolling Region`` / ``Data Area`` otherwise steal checkbox clicks.
    scrolling_region = {
        "name": "Scrolling Region",
        "value": "",
        "control_type": "group",
        "bbox": [120, 174, 1515, 605],
        "efp_host": {
            "name": "Scrolling Region",
            "value": "",
            "control_type": "group",
            "bbox": [120, 174, 1515, 605],
        },
    }
    assert efp_payload_is_child_hosting_container(scrolling_region)
    assert not efp_payload_opens_uia_hub(scrolling_region)
    data_area = {
        "name": "Data Area",
        "value": "",
        "control_type": "group",
        "bbox": [810, 446, 109, 137],
        "efp_host": {
            "name": "Data Area",
            "value": "",
            "control_type": "group",
            "bbox": [810, 446, 109, 137],
        },
    }
    assert efp_payload_is_child_hosting_container(data_area)
    assert not efp_payload_opens_uia_hub(data_area)
    # Small pane (well under any former ~40% window-area gate) with efp_host.
    small_pane = {
        "name": "內容區",
        "value": "",
        "control_type": "pane",
        "bbox": [100, 100, 80, 60],
    }
    assert efp_payload_is_child_hosting_container(small_pane)
    assert not efp_payload_opens_uia_hub(small_pane)
    assert efp_payload_opens_uia_hub(
        {
            **small_pane,
            "efp_host": {
                "name": "內容區",
                "value": "",
                "control_type": "pane",
                "bbox": [100, 100, 80, 60],
            },
        }
    )
    # Weak chrome / Desktop exclusions even among container types.
    assert not efp_payload_is_child_hosting_container(
        {
            "name": "CoreInput",
            "value": "",
            "control_type": "pane",
            "bbox": [1, 1, 100, 100],
        }
    )
    assert not efp_payload_is_child_hosting_container(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list",
            "bbox": [0, 0, 1918, 920],
        }
    )
    # Shell Desktop root (event_001 shape: empty control_type + full desktop
    # bbox) must not open hub so point-child drill can promote the icon.
    desktop_root = {
        "name": "桌面",
        "value": "",
        "bbox": [0, 0, 1918, 920],
        "parents": [
            {"control_type": "input", "name": "Program Manager"},
            {"control_type": "input", "name": "桌面 1"},
        ],
    }
    assert not efp_payload_is_usable_labeled_leaf(desktop_root)
    assert not efp_payload_opens_uia_hub(desktop_root)
    assert not efp_payload_opens_uia_hub(
        {"name": "Desktop 1", "value": "", "bbox": [0, 0, 1920, 1080]}
    )
    assert not efp_payload_opens_uia_hub(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list",
            "bbox": [0, 0, 1918, 920],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list_item",
            "bbox": [0, 0, 1918, 920],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "Position", "value": "", "bbox": [1, 1, 0, 10]}
    )
    assert not efp_payload_opens_uia_hub(None)


def test_efp_payload_is_usable_labeled_leaf_allows_input() -> None:
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "名稱",
            "value": "活頁簿2.xlsx",
            "control_type": "input",
            "bbox": [375, 981, 462, 21],
        }
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {
            "name": "CoreInput",
            "value": "",
            "control_type": "input",
            "bbox": [500, 155, 832, 864],
        }
    )


def test_select_efp_point_child_promotee_picks_smallest_usable() -> None:
    large = {
        "name": "檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 560, 80, 80],
    }
    small = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "button",
        "bbox": [910, 570, 40, 40],
    }
    weak = {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 10, 10],
    }
    picked = select_efp_point_child_promotee([large, weak, small])
    assert picked is not None
    assert picked["name"] == "Launch 檔案總管"
    assert picked["bbox"] == [910, 570, 40, 40]
    assert select_efp_point_child_promotee([weak]) is None
    assert select_efp_point_child_promotee([]) is None
    assert select_efp_point_child_promotee(None) is None


def test_select_efp_point_child_promotee_list_item_under_items_view() -> None:
    """List host is non-hub; under-cursor Explorer folder list_item still opens hub."""
    host = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
    }
    folder = {
        "name": "新增資料夾 (2)",
        "value": "新增資料夾 (2)",
        "control_type": "list_item",
        "bbox": [800, 200, 90, 100],
    }
    assert not efp_payload_opens_uia_hub(host)
    picked = select_efp_point_child_promotee([host, folder])
    assert picked is not None
    assert picked["name"] == "新增資料夾 (2)"
    assert picked["control_type"] == "list_item"
    assert efp_payload_opens_uia_hub(picked)


def test_select_efp_point_child_promotee_list_item_under_desktop_root() -> None:
    """Desktop root is non-hub; under-cursor shortcut list_item still opens hub."""
    host = {
        "name": "桌面",
        "value": "",
        "bbox": [0, 0, 1918, 920],
    }
    icon = {
        "name": "WinMaster7 Console",
        "value": "",
        "control_type": "list_item",
        "bbox": [76, 110, 76, 85],
    }
    assert not efp_payload_opens_uia_hub(host)
    picked = select_efp_point_child_promotee([host, icon])
    assert picked is not None
    assert picked["name"] == "WinMaster7 Console"
    assert picked["control_type"] == "list_item"
    assert efp_payload_opens_uia_hub(picked)


def test_efp_host_snapshot_and_promoted_payload_open_hub() -> None:
    from src.recorder.uia_probe import _efp_host_snapshot_from_leaf_payload

    host = {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 832, 864],
        "parents": [{"name": "搜尋"}],
    }
    child = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 570, 50, 50],
    }
    assert not efp_payload_opens_uia_hub(host)
    snap = _efp_host_snapshot_from_leaf_payload(host)
    assert snap == {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 832, 864],
    }
    promotee = select_efp_point_child_promotee([child])
    assert promotee is not None
    assert efp_payload_opens_uia_hub(promotee)
    # Wire-shaped payload after promote keeps host sidecar.
    out = dict(promotee)
    out["efp_host"] = snap
    out["children"] = [child]
    assert efp_payload_opens_uia_hub(out)
    assert out["efp_host"]["name"] == "CoreInput"


def test_efp_behind_flyout_fallthrough_detector() -> None:
    """Fail event_006 punch-through vs success event_002 popup leaf."""
    fallthrough = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "parents": [
            {
                "control_type": "pane",
                "name": "Shell 資料夾檢視",
                "automation_id": "listview",
            }
        ],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
    }
    popup_leaf = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [859, 519, 255, 37],
        "parents": [
            {"name": "快顯", "automation_id": "OverflowPopup"},
            {"control_type": "input", "name": "快顯主機"},
        ],
    }
    assert efp_payload_belongs_to_flyout(popup_leaf) is True
    assert efp_payload_belongs_to_flyout(fallthrough) is False
    assert efp_payload_is_behind_flyout_fallthrough(fallthrough, 28707682) is True
    assert efp_payload_is_behind_flyout_fallthrough(popup_leaf, 28707682) is False
    assert efp_payload_is_behind_flyout_fallthrough(fallthrough, None) is False
    assert efp_payload_opens_uia_hub(fallthrough) is True
    from src.recorder.uia_probe import _strip_behind_flyout_fallthrough_hub

    stripped = dict(fallthrough)
    _strip_behind_flyout_fallthrough_hub(stripped)
    assert "efp_host" not in stripped
    assert efp_payload_opens_uia_hub(stripped) is False


def test_flyout_hwnd_at_point_uses_resolve_click_window(monkeypatch) -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    calls: list[tuple[int, int]] = []

    def fake_resolve(x: int, y: int):
        calls.append((x, y))
        return ClickWindowInfo(
            hwnd=59642694,
            title="快顯主機",
            process_name="explorer.exe",
            left=843,
            top=356,
            width=287,
            height=388,
            is_maximized=False,
            is_flyout=True,
            class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        )

    monkeypatch.setattr(os, "name", "nt")
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_click_window", fake_resolve
    )
    assert flyout_hwnd_at_point(923, 536) == 59642694
    assert calls == [(923, 536)]

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_click_window",
        lambda *_a, **_k: ClickWindowInfo(
            hwnd=1,
            title="檔案總管",
            process_name="explorer.exe",
            left=0,
            top=0,
            width=100,
            height=100,
            is_maximized=False,
            is_flyout=False,
            class_name="CabinetWClass",
        ),
    )
    assert flyout_hwnd_at_point(10, 10) is None


def test_try_flyout_hwnd_scoped_leaf_promotes_menu_item(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    menu_el = object()
    released: list[object] = []
    menu_payload = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [859, 519, 255, 37],
        "parents": [{"name": "快顯", "automation_id": "OverflowPopup"}],
    }
    handle_calls: list[tuple[int, int, int]] = []

    def fake_handle_leaf(_a, hwnd, x, y):
        handle_calls.append((int(hwnd), int(x), int(y)))
        return menu_el, [dict(menu_payload)]

    patch_package_global(monkeypatch, mod, "_element_from_handle_point_leaf", fake_handle_leaf)

    def fake_apply(out, element, automation=None):
        assert element is menu_el
        out.clear()
        out.update(menu_payload)

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_FLYOUT_EFP_RETRY_DELAY_S", 0.0)

    out: dict = {}
    promoted = mod._try_flyout_hwnd_scoped_leaf(None, 59642694, 923, 536, out)
    assert promoted is menu_el
    assert out["name"] == "新增"
    assert out["control_type"] == "menu_item"
    assert efp_payload_opens_uia_hub(out) is True
    assert handle_calls == [(59642694, 923, 536)]
    assert released == []


def test_try_flyout_hwnd_scoped_leaf_retries_then_misses(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_handle_leaf(*_a, **_k):
        calls["n"] += 1
        return None, []

    patch_package_global(monkeypatch, mod, "_element_from_handle_point_leaf", fake_handle_leaf)
    patch_package_global(monkeypatch, mod, "_FLYOUT_EFP_RETRY_DELAY_S", 0.01)
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(float(s)))

    out: dict = {"keep": 1}
    promoted = mod._try_flyout_hwnd_scoped_leaf(None, 1, 10, 20, out)
    assert promoted is None
    assert calls["n"] == 2
    assert sleeps == [0.01]
    assert out == {"keep": 1}


def test_element_from_handle_point_leaf_releases_root(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    root = object()
    promotee = object()
    released: list[object] = []

    patch_package_global(monkeypatch, mod, "_element_from_handle", lambda _a, _h: root)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda _a, r, _x, _y: (promotee, [{"name": "新增"}])
        if r is root
        else (None, []),
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))

    el, children = mod._element_from_handle_point_leaf(None, 99, 1, 2)
    assert el is promotee
    assert children == [{"name": "新增"}]
    assert released == [root]


def test_non_flyout_efp_leaf_still_opens_hub() -> None:
    """Ordinary labeled leaves remain hub-openable (non-flyout path unchanged)."""
    leaf = {
        "name": "G8",
        "value": "",
        "control_type": "data_item",
        "bbox": [466, 477, 72, 22],
    }
    assert efp_payload_opens_uia_hub(leaf) is True
    assert efp_payload_is_behind_flyout_fallthrough(leaf, None) is False
    # Empty-container Items View still opens hub when not under a flyout.
    items = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
    }
    assert efp_payload_opens_uia_hub(items) is True
    assert efp_payload_is_behind_flyout_fallthrough(items, 0) is False


def test_efp_point_children_and_promote_picks_smallest_from_walk(
    monkeypatch,
) -> None:
    from src.recorder import uia_probe as mod

    large = {
        "name": "檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 560, 80, 80],
    }
    small = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "button",
        "bbox": [910, 570, 40, 40],
    }
    el_large = object()
    el_small = object()
    leaf = object()
    walk_roots: list[object] = []
    released: list[object] = []

    def _fake_walk(automation, root, x, y, *, budgets=None):
        walk_roots.append(root)
        return [(el_large, large), (el_small, small)]

    patch_package_global(monkeypatch, mod, "_walk_efp_point_children", _fake_walk)
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_com_addref", lambda ptr: None)

    promoted, children = mod._efp_point_children_and_promote(None, leaf, 920, 590)
    assert walk_roots == [leaf]  # usable hit → no parent climb
    assert promoted is el_small
    assert children[0]["name"] == "Launch 檔案總管"
    assert children[1]["name"] == "檔案總管"
    assert el_large in released and el_small in released


def test_efp_point_children_and_promote_climbs_one_parent(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    child = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 570, 50, 50],
    }
    leaf = object()
    parent = object()
    child_el = object()
    walk_roots: list[object] = []
    released: list[object] = []

    def _fake_walk(automation, root, x, y, *, budgets=None):
        walk_roots.append(root)
        if root is parent:
            return [(child_el, child)]
        return []

    patch_package_global(monkeypatch, mod, "_walk_efp_point_children", _fake_walk)
    patch_package_global(monkeypatch, mod, "_control_view_parent", lambda _a, _e: parent)
    patch_package_global(
        monkeypatch,
        mod, "_element_bounding_xyxy", lambda _e: (0, 0, 2000, 2000)
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_com_addref", lambda ptr: None)

    promoted, children = mod._efp_point_children_and_promote(None, leaf, 920, 590)
    assert walk_roots == [leaf, parent]
    assert promoted is child_el
    assert children == [child]
    assert parent in released
    assert child_el in released


def test_promote_weak_efp_leaf_element_if_needed_replaces_coreinput(
    monkeypatch,
) -> None:
    """Replay EFP probe helper: CoreInput host → Launch 檔案總管 tile."""
    from src.recorder import uia_probe as mod

    host = object()
    tile = object()
    released: list[object] = []

    def fake_apply(out, element, automation=None):
        out.clear()
        if element is host:
            out.update(
                {
                    "name": "CoreInput",
                    "value": "",
                    "control_type": "input",
                    "bbox": [522, 155, 832, 864],
                }
            )
        else:
            out.update(
                {
                    "name": "Launch 檔案總管",
                    "value": "",
                    "control_type": "hyperlink",
                    "bbox": [882, 559, 114, 111],
                }
            )

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda _a, _e, _x, _y: (
            tile,
            [
                {
                    "name": "Launch 檔案總管",
                    "value": "",
                    "control_type": "hyperlink",
                    "bbox": [882, 559, 114, 111],
                }
            ],
        ),
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))

    out = mod._promote_weak_efp_leaf_element_if_needed(None, host, 940, 591)
    assert out is tile
    assert host in released


def test_promote_weak_efp_leaf_element_if_needed_keeps_usable_leaf(
    monkeypatch,
) -> None:
    from src.recorder import uia_probe as mod

    leaf_el = object()
    promote_calls: list[tuple] = []

    def fake_apply(out, element, automation=None):
        out.clear()
        out.update(
            {
                "name": "Launch 檔案總管",
                "value": "",
                "control_type": "hyperlink",
                "bbox": [882, 559, 114, 111],
            }
        )

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda *a, **k: promote_calls.append((a, k)) or (None, []),
    )

    out = mod._promote_weak_efp_leaf_element_if_needed(None, leaf_el, 940, 591)
    assert out is leaf_el
    assert promote_calls == []


def test_usable_efp_leaf_skips_point_child_drill() -> None:
    leaf = {
        "name": "G8",
        "value": "",
        "control_type": "data_item",
        "bbox": [466, 477, 72, 22],
    }
    # Impl only drills when opens_uia_hub is false; usable leaves skip.
    assert efp_payload_opens_uia_hub(leaf) is True
    assert not efp_payload_opens_uia_hub(
        {
            "name": "CoreInput",
            "control_type": "input",
            "bbox": [500, 155, 832, 864],
        }
    )


def test_select_uia_field_clip_picks_smallest_containing_caret() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (150, 100)
    outer = (50, 50, 400, 200)
    inner = (100, 80, 220, 120)
    other = (500, 80, 600, 120)

    def _enumerate(_hwnd: int):
        return [outer, inner, other]

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=_enumerate,
        focused_rect_fn=lambda: None,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen == inner


def test_select_uia_field_clip_rejects_window_sized_document() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (400, 300)
    sheet = (0, 0, 800, 600)  # whole window Document

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=lambda _hwnd: [sheet],
        focused_rect_fn=lambda: None,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen is None


def test_select_uia_field_clip_includes_focused_edit() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (120, 90)
    focused = (100, 80, 300, 110)

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=lambda _hwnd: [],
        focused_rect_fn=lambda: focused,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen == focused


def test_sample_uia_ocr_clip_rect_skips_wide_focus() -> None:
    from src.recorder.uia_probe import sample_uia_ocr_clip_rect

    calls: list[tuple[int, int]] = []

    def _select(caret_xy, **_kwargs):
        calls.append(caret_xy)
        return (10, 20, 30, 40)

    assert (
        sample_uia_ocr_clip_rect(
            caret_xy=(50, 50),
            focus_rect=(10, 40, 400, 70),  # wide field, not caret-thin
            select_fn=_select,
        )
        is None
    )
    assert calls == []

    assert sample_uia_ocr_clip_rect(
        caret_xy=(50, 50),
        focus_rect=(50, 40, 51, 60),
        select_fn=_select,
    ) == (10, 20, 30, 40)
    assert calls == [(50, 50)]


def test_walk_visit_score_prefers_near_cursor_and_penalizes_offscreen() -> None:
    from src.recorder.uia_probe import (
        chebyshev_distance_point_to_xyxy,
        walk_visit_score,
    )

    clip = (0, 0, 1000, 1000)
    near = (90, 90, 110, 110)
    far = (800, 800, 820, 820)
    off = (2000, 2000, 2010, 2010)
    cursor = (100, 100)
    assert chebyshev_distance_point_to_xyxy(100, 100, near) == 0
    assert walk_visit_score(near, clip=clip, cursor_xy=cursor) < walk_visit_score(
        far, clip=clip, cursor_xy=cursor
    )
    assert walk_visit_score(off, clip=clip, cursor_xy=cursor) > walk_visit_score(
        far, clip=clip, cursor_xy=cursor
    )
    assert walk_visit_score(None, clip=clip, cursor_xy=cursor) > walk_visit_score(
        off, clip=clip, cursor_xy=cursor
    )


def test_budgeted_priority_walk_stops_on_max_hits_near_cursor_first() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    # Flat siblings under an implicit root: ids 0..4 with bboxes left-to-right.
    boxes = {
        0: (0, 0, 10, 10),
        1: (100, 0, 110, 10),
        2: (200, 0, 210, 10),
        3: (300, 0, 310, 10),
        4: (400, 0, 410, 10),
    }
    children = {n: [] for n in boxes}
    matched: list[int] = []
    released: list[int] = []

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: True,
        on_match=lambda n: matched.append(n),
        node_children=lambda n: list(children[n]),
        release_node=lambda n: released.append(n),
        clip=(0, 0, 1000, 1000),
        cursor_xy=(205, 5),
        budgets=WalkBudgets(
            max_hits=2,
            max_nodes=100,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.truncated is True
    assert result.stop_reason == "max_hits"
    assert result.hits == 2
    assert matched[0] == 2  # closest to cursor
    assert set(released) == set(boxes.keys())


def test_budgeted_priority_walk_stops_on_max_nodes() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {i: (i * 10, 0, i * 10 + 5, 5) for i in range(10)}
    matched: list[int] = []

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: False,
        on_match=lambda n: matched.append(n),
        node_children=lambda _n: [],
        release_node=lambda _n: None,
        clip=(0, 0, 1000, 1000),
        cursor_xy=None,
        budgets=WalkBudgets(
            max_hits=500,
            max_nodes=3,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.truncated is True
    assert result.stop_reason == "max_nodes"
    assert result.nodes == 3
    assert matched == []


def test_budgeted_priority_walk_sibling_cap_keeps_nearest_children() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    # Root seed is parent 0; it expands to many children. Cap keeps 2 nearest.
    boxes = {
        0: (0, 0, 500, 500),
        1: (10, 10, 20, 20),
        2: (100, 10, 110, 20),
        3: (200, 10, 210, 20),
        4: (300, 10, 310, 20),
    }
    children = {
        0: [1, 2, 3, 4],
        1: [],
        2: [],
        3: [],
        4: [],
    }
    matched: list[int] = []
    visited: list[int] = []

    def _on_match(n: int) -> None:
        matched.append(n)

    def _release(n: int) -> None:
        visited.append(n)

    result = run_budgeted_priority_walk(
        [0],
        node_bbox=lambda n: boxes[n],
        node_matches=lambda n: n != 0,
        on_match=_on_match,
        node_children=lambda n: list(children[n]),
        release_node=_release,
        clip=(0, 0, 1000, 1000),
        cursor_xy=(15, 15),
        budgets=WalkBudgets(
            max_hits=50,
            max_nodes=50,
            max_seconds=5.0,
            max_children_per_parent=2,
        ),
    )
    assert result.truncated is False
    assert result.stop_reason == "complete"
    assert set(matched) == {1, 2}
    # Dropped siblings are released without becoming matches.
    assert 3 not in matched and 4 not in matched
    assert set(visited) >= {0, 1, 2, 3, 4}


def test_budgeted_priority_walk_stops_on_max_seconds() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {i: (i, 0, i + 1, 1) for i in range(5)}
    ticks = {"t": 0.0}

    def _clock() -> float:
        # Advance past budget after the first visit check inside the loop.
        ticks["t"] += 1.0
        return float(ticks["t"])

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: True,
        on_match=lambda _n: None,
        node_children=lambda _n: [],
        release_node=lambda _n: None,
        clip=(0, 0, 100, 100),
        cursor_xy=None,
        budgets=WalkBudgets(
            max_hits=500,
            max_nodes=500,
            max_seconds=0.5,
            max_children_per_parent=80,
        ),
        clock=_clock,
    )
    assert result.truncated is True
    assert result.stop_reason == "max_seconds"


def test_uia_worker_call_runs_and_is_reentrant() -> None:
    from src.recorder.uia_thread import uia_call, uia_worker_is_current_thread

    marker: list[bool] = []

    def _inner() -> str:
        marker.append(uia_worker_is_current_thread())
        return "ok"

    def _outer() -> str:
        assert uia_worker_is_current_thread()
        return uia_call(_inner, timeout_s=2.5) or ""

    assert uia_call(_outer, timeout_s=2.5) == "ok"
    assert marker == [True]


def test_default_walk_budgets_match_short_limits() -> None:
    from src.recorder.uia_probe import (
        WalkBudgets,
        _SNAPSHOT_UIA_ENRICH_TIMEOUT_S,
        _SNAPSHOT_UIA_TIMEOUT_S,
    )

    budgets = WalkBudgets()
    assert budgets.max_hits == 500
    assert budgets.max_nodes == 4000
    assert budgets.max_seconds == 5.0
    assert _SNAPSHOT_UIA_TIMEOUT_S == 5.5
    assert _SNAPSHOT_UIA_ENRICH_TIMEOUT_S == 15.0


def test_default_walk_budgets_reads_agent_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import default_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 10.0, "max_hits": 350, "max_nodes": 2500},
    )
    budgets = default_walk_budgets()
    assert budgets.max_seconds == 10.0
    assert budgets.max_hits == 350
    assert budgets.max_nodes == 2500


def test_hover_walk_budgets_cap_below_settle_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 30.0, "max_hits": 2000, "max_nodes": 20000},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 2.0,
            "max_hits": 120,
            "max_nodes": 1000,
            "roi_half_px": 400,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 120
    assert budgets.max_nodes == 1000
    assert budgets.max_seconds == 2.0


def test_hover_walk_budgets_respect_lower_settle_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 1.5, "max_hits": 80, "max_nodes": 500},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 2.0,
            "max_hits": 120,
            "max_nodes": 1000,
            "roi_half_px": 400,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 80
    assert budgets.max_nodes == 500
    assert budgets.max_seconds == 1.5


def test_hover_walk_budgets_use_hover_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_cursor_roi_half_px, hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 10.0, "max_hits": 500, "max_nodes": 4000},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 1.25,
            "max_hits": 60,
            "max_nodes": 450,
            "roi_half_px": 275,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 60
    assert budgets.max_nodes == 450
    assert budgets.max_seconds == 1.25
    assert hover_cursor_roi_half_px() == 275


def test_cursor_roi_clip_xyxy_clamps_to_root() -> None:
    from src.recorder.uia_probe import cursor_roi_clip_xyxy

    roi = cursor_roi_clip_xyxy(
        (100, 100),
        half_px=50,
        clamp_to=(80, 80, 120, 120),
    )
    assert roi == (80, 80, 120, 120)


def test_budgeted_priority_walk_skips_children_outside_clip() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {
        0: (0, 0, 20, 20),
        1: (5, 5, 10, 10),  # inside clip
        2: (500, 500, 510, 510),  # outside clip — should not enqueue
    }
    children = {0: [1, 2], 1: [], 2: []}
    matched: list[int] = []
    released: list[int] = []

    result = run_budgeted_priority_walk(
        [0],
        node_bbox=lambda n: boxes[n],
        node_matches=lambda n: n != 0,
        on_match=lambda n: matched.append(n),
        node_children=lambda n: list(children[n]),
        release_node=lambda n: released.append(n),
        clip=(0, 0, 50, 50),
        cursor_xy=(8, 8),
        budgets=WalkBudgets(
            max_hits=50,
            max_nodes=50,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.stop_reason == "complete"
    assert matched == [1]
    assert 2 in released
    assert 2 not in matched


def test_snapshot_uia_hover_subtree_uses_hover_budgets_and_roi(monkeypatch) -> None:
    from src.recorder import uia_probe as uia

    captured: dict = {}

    def _fake_snap(hwnd, **kwargs):
        captured.update(kwargs)
        captured["hwnd"] = hwnd
        return {"window": [0, 0, 10, 10], "inputs": [], "scrollbars": [], "texts": []}

    patch_package_global(monkeypatch, uia, "snapshot_uia_screen", _fake_snap)
    patch_package_global(
        monkeypatch,
        uia,
        "hover_walk_budgets",
        lambda: uia.WalkBudgets(
            max_hits=120, max_nodes=1000, max_seconds=2.0, max_children_per_parent=80
        ),
    )
    patch_package_global(monkeypatch, uia, "hover_cursor_roi_half_px", lambda: 400)
    out = uia.snapshot_uia_hover_subtree(55, 100, 200)
    assert out is not None
    assert captured["hwnd"] == 55
    assert captured["cursor_xy"] == (100, 200)
    assert captured["wait"] is False
    assert captured["cursor_roi_half_px"] == 400
    assert captured["budgets"].max_hits == 120
    assert captured["budgets"].max_nodes == 1000
    assert captured["budgets"].max_seconds == 2.0


def test_snapshot_uia_timeouts_derived_from_budgets() -> None:
    from src.recorder.uia_probe import (
        WalkBudgets,
        snapshot_uia_timeouts_for_budgets,
    )

    budgets = WalkBudgets(max_seconds=10.0, max_hits=300, max_nodes=2000)
    assert snapshot_uia_timeouts_for_budgets(budgets, enrich=False) == 10.5
    assert snapshot_uia_timeouts_for_budgets(budgets, enrich=True) == 20.0
    short = WalkBudgets(max_seconds=5.0, max_hits=500, max_nodes=4000)
    assert snapshot_uia_timeouts_for_budgets(short, enrich=True) == 15.0


def test_snapshot_uia_screen_wait_false_skips_when_busy() -> None:
    from src.recorder import uia_probe as uia

    assert uia._SNAPSHOT_FINDALL_LOCK.acquire(blocking=False)
    try:
        assert uia.snapshot_uia_screen(1, wait=False) is None
        assert uia.snapshot_uia_hover_subtree(1, 10, 20) is None
    finally:
        uia._SNAPSHOT_FINDALL_LOCK.release()


def test_uia_text_element_at_point_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _uia_text_element_at_point_impl,
        uia_text_element_at_point,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = ("Label", (10, 20, 30, 40), "text", "Label", "")
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _uia_text_element_at_point_impl
        assert args == (11, 22)
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert uia_text_element_at_point(11, 22) == expected
    assert len(calls) == 1


def test_uia_focused_element_snapshot_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _uia_focused_element_snapshot_impl,
        uia_focused_element_snapshot,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = {"name": "Docs", "bbox": [1, 2, 3, 4], "control_type": "tree_item"}
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _uia_focused_element_snapshot_impl
        assert args == ()
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert uia_focused_element_snapshot() == expected
    assert len(calls) == 1


def test_enumerate_ocr_clip_field_screen_xyxy_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _enumerate_ocr_clip_field_screen_xyxy_impl,
        enumerate_ocr_clip_field_screen_xyxy,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = [(10, 20, 30, 40), (50, 60, 70, 80)]
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _enumerate_ocr_clip_field_screen_xyxy_impl
        assert args == (99,)
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert enumerate_ocr_clip_field_screen_xyxy(99) == expected
    assert len(calls) == 1


def test_parents_chains_agree_single_mismatch_with_strong_deeper_anchor() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_search = [
        {
            "control_type": "hyperlink",
            "name": "Top apps",
            "automation_id": "LocalTopApps56dfd24d807868",
        },
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "搜尋",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    live_search = [
        {
            "control_type": "hyperlink",
            "name": "熱門應用程式",
            "automation_id": "LocalTopAppsddfe65f49eaf28",
        },
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "搜尋",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    # Exact Step 16 SearchHost case: localized + dynamic-id hyperlink wrapper
    # backed by pane(root) + document("搜尋", RootWebArea).
    assert parents_chains_agree(recorded_search, live_search)

    # Backed by matching automation_id + control_type alone when live stops early.
    assert parents_chains_agree(recorded_search, live_search[:2])

    # Mismatched control_type on the volatile wrapper must still reject.
    live_wrong_ct = [
        {
            "control_type": "button",
            "name": "熱門應用程式",
            "automation_id": "LocalTopAppsddfe65f49eaf28",
        },
        *live_search[1:],
    ]
    assert not parents_chains_agree(recorded_search, live_wrong_ct)

    # Item-level discriminators (tree_item, list_item, ...) must never tolerate
    # a mismatch even with a strong deeper anchor.
    assert not parents_chains_agree(
        [
            {"control_type": "list_item", "name": "Row 1"},
            {"control_type": "window", "name": "Main Window"},
        ],
        [
            {"control_type": "list_item", "name": "Row 2"},
            {"control_type": "window", "name": "Main Window"},
        ],
    )
    # Sibling combo identity is not a volatile wrapper. 保管人 Open must not
    # agree with 放置部門 Open just because the later form panes match.
    assert not parents_chains_agree(
        [
            {"control_type": "combo_box"},
            {
                "control_type": "combo_box",
                "name": "保管人|ComboBox|txt_PC_Custodian",
                "automation_id": "txt_PC_Custodian",
            },
            {"control_type": "pane", "automation_id": "EditPanel"},
            {"name": "編輯電腦資產"},
        ],
        [
            {"control_type": "combo_box"},
            {
                "control_type": "combo_box",
                "name": "放置部門|ComboBox|txt_PC_OU",
                "automation_id": "txt_PC_OU",
            },
            {"control_type": "pane", "automation_id": "EditPanel"},
            {"name": "編輯電腦資產"},
        ],
    )

    # Single-node chain or Desktop-root-only tail has no strong deeper anchor.
    assert not parents_chains_agree(
        [{"control_type": "hyperlink", "name": "Top apps"}],
        [{"control_type": "hyperlink", "name": "熱門應用程式"}],
    )
    assert not parents_chains_agree(
        [
            {"control_type": "hyperlink", "name": "Top apps"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
        [
            {"control_type": "hyperlink", "name": "熱門應用程式"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
    )

    # Two mismatched ancestors must reject.
    live_two_mismatches = [
        live_search[0],
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "Other Page",
            "automation_id": "RootWebArea",
        },
    ]
    assert not parents_chains_agree(recorded_search, live_two_mismatches)


def test_parents_chains_agree_skips_extra_live_generic_wrappers() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    # Expanded YouTube guide「更多」: live inserts header-entry/header/guide
    # generic groups before the document node that the recorded chain has
    # earlier; skipping the extra unnamed wrappers must realign, not reject.
    recorded = [
        {"control_type": "group"},
        {"control_type": "group"},
        {"control_type": "group"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "weather - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    live_expanded = [
        {"control_type": "group", "automation_id": "header-entry"},
        {"control_type": "group", "automation_id": "header"},
        {"control_type": "group", "automation_id": "guide"},
        {"control_type": "group"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "weather - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    assert parents_chains_agree(recorded, live_expanded)

    # A genuinely different document still rejects after the skipped wrappers.
    live_other_doc = [
        *live_expanded[:-2],
        {
            "control_type": "document",
            "name": "Other - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    assert not parents_chains_agree(recorded, live_other_doc)


def test_parents_chains_agree_tolerates_generic_list_row_after_agreed_parent() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_header = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 1"},
        {"automation_id": "grid_PC"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
        {"control_type": "pane", "automation_id": "panel_PC"},
    ]
    live_header = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 5"},
        {"automation_id": "grid_PC"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
        {"control_type": "pane", "automation_id": "panel_PC"},
    ]
    # Full chain, 4-node chain, and truncated 2-node synth climb all agree.
    assert parents_chains_agree(recorded_header, live_header)
    assert parents_chains_agree(recorded_header, live_header[:4])
    assert parents_chains_agree(recorded_header, live_header[:2])

    # Immediate row parent (no agreed usable ancestor before it) must still reject.
    assert not parents_chains_agree(
        [
            {"control_type": "tree_item", "name": "清單 row 1"},
            {"automation_id": "grid_PC"},
            {"control_type": "pane", "automation_id": "wmPanel_PC"},
        ],
        [
            {"control_type": "tree_item", "name": "清單 row 5"},
            {"automation_id": "grid_PC"},
            {"control_type": "pane", "automation_id": "wmPanel_PC"},
        ],
    )

    # Conflicting deeper automation_id after generic row mismatch must reject.
    live_wrong_grid = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 5"},
        {"automation_id": "grid_Other"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
    ]
    assert not parents_chains_agree(recorded_header, live_wrong_grid)

    # Non-generic tree_item names must still reject even after Column Headers.
    assert not parents_chains_agree(
        [
            {"control_type": "group", "name": "Column Headers"},
            {"control_type": "tree_item", "name": "工程部 (12)"},
            {"automation_id": "grid_PC"},
        ],
        [
            {"control_type": "group", "name": "Column Headers"},
            {"control_type": "tree_item", "name": "研發部 (0)"},
            {"automation_id": "grid_PC"},
        ],
    )


def test_parents_chains_agree_tolerates_top_level_window_app_suffix_match() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_notepad = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0150 20261223 - 記事本"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    live_notepad = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0154 20261223 - 記事本"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    assert parents_chains_agree(recorded_notepad, live_notepad)

    # Different app suffix must still reject.
    live_other_app = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0154 20261223 - Word"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    assert not parents_chains_agree(recorded_notepad, live_other_app)

    # Non-window node sharing a " - " suffix must still reject.
    assert not parents_chains_agree(
        [
            {"control_type": "list_item", "name": "Item A - 記事本"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
        [
            {"control_type": "list_item", "name": "Item B - 記事本"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
    )


def test_parents_chain_and_leaf_meta_at_point_promote_weak_efp_host(
    monkeypatch,
) -> None:
    import ctypes
    from src.recorder import uia_probe as uia_mod

    class _FakeOle32:
        def CoInitializeEx(self, _reserved, _coinit):
            return uia_mod._S_FALSE

        def CoCreateInstance(self, _clsid, _outer, _ctx, _iid, out_ptr):
            out_ptr._obj.value = 111
            return uia_mod._S_OK

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    monkeypatch.setattr(
        ctypes,
        "windll",
        type("W", (), {"ole32": _FakeOle32()})(),
        raising=False,
    )
    patch_package_global(monkeypatch, uia_mod, "_guid_from_string", lambda _s: ctypes.c_int(0))
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _ptr: None)

    raw_host = ctypes.c_void_p(222)
    promoted_leaf = ctypes.c_void_p(333)
    promote_calls: list[tuple[int, int, int]] = []

    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_from_point",
        lambda _auto, x, y: raw_host,
    )

    def fake_promote(_auto, el, x, y):
        promote_calls.append((int(el.value), int(x), int(y)))
        return promoted_leaf

    patch_package_global(
        monkeypatch,
        uia_mod, "_promote_weak_efp_leaf_element_if_needed", fake_promote
    )

    seen_chain_el: list[int] = []

    def fake_parents_chain(_auto, el):
        seen_chain_el.append(int(el.value))
        return [{"control_type": "hyperlink", "name": "熱門應用程式"}]

    patch_package_global(monkeypatch, uia_mod, "_element_parents_chain", fake_parents_chain)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_control_type",
        lambda el: 50005 if int(el.value) == 333 else 50033,
    )
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_toggle_state",
        lambda el: "on" if int(el.value) == 333 else None,
    )

    chain = uia_mod._parents_chain_at_point_impl(940, 629)
    meta = uia_mod._efp_leaf_meta_at_point_impl(940, 629)

    assert chain == [{"control_type": "hyperlink", "name": "熱門應用程式"}]
    assert seen_chain_el == [333]
    assert meta == {"control_type": "hyperlink", "toggle_state": "on"}
    assert promote_calls == [(222, 940, 629), (222, 940, 629)]


def _unlabeled_textbox_wrapper_efp(
    *,
    name: str = "財產編號|Textbox|txt_PC_AssetSN",
    bbox: list[int] | None = None,
    parent_bbox: list[int] | None = None,
) -> dict:
    leaf_bbox = list(bbox or [215, 274, 1353, 21])
    return {
        "bbox": leaf_bbox,
        "control_type": "tree_item",
        "parents": [
            {
                "control_type": "pane",
                "name": name,
                "automation_id": "txt_PC_AssetSN",
                "bbox": list(parent_bbox or leaf_bbox),
            },
            {
                "control_type": "pane",
                "automation_id": "EditPanel",
                "bbox": [115, 134, 1531, 649],
            },
        ],
    }


def test_promote_efp_same_bbox_named_wrapper_opens_hub() -> None:
    from src.recorder.uia_probe import (
        efp_payload_opens_uia_hub,
        promote_efp_same_bbox_named_wrapper,
    )

    for field_name, bbox in (
        ("財產編號|Textbox|txt_PC_AssetSN", [215, 274, 1353, 21]),
        ("機殼序號|Textbox|txt_PC_CaseSN", [215, 309, 1353, 21]),
        ("機型廠牌|Textbox|txt_Define4", [215, 554, 1353, 21]),
    ):
        payload = _unlabeled_textbox_wrapper_efp(name=field_name, bbox=bbox)
        assert efp_payload_opens_uia_hub(payload) is False
        assert promote_efp_same_bbox_named_wrapper(payload) is True
        assert payload["name"] == field_name
        assert payload["control_type"] == "input"
        assert payload["bbox"] == bbox
        assert payload["parents"][0]["name"] == field_name
        assert payload["efp_host"]["control_type"] == "tree_item"
        assert efp_payload_opens_uia_hub(payload) is True
        assert promote_efp_same_bbox_named_wrapper(payload) is False
        assert payload["name"] == field_name


def test_promote_efp_same_bbox_named_wrapper_allows_one_pixel_drift() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    payload = _unlabeled_textbox_wrapper_efp(
        parent_bbox=[216, 273, 1353, 22],
    )
    assert promote_efp_same_bbox_named_wrapper(payload) is True
    payload = _unlabeled_textbox_wrapper_efp(
        parent_bbox=[217, 274, 1353, 21],
    )
    assert promote_efp_same_bbox_named_wrapper(payload) is False


def test_promote_efp_same_bbox_named_wrapper_rejects_larger_hosts() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    payload = _unlabeled_textbox_wrapper_efp()
    payload["parents"] = [
        {
            "control_type": "pane",
            "automation_id": "EditPanel",
            "name": "編輯電腦資產|Textbox|panel",
            "bbox": [115, 134, 1531, 649],
        }
    ]
    assert promote_efp_same_bbox_named_wrapper(payload) is False

    grid = {
        "name": "電腦名稱",
        "value": "SERVER2019-L",
        "bbox": [446, 271, 130, 22],
        "control_type": "data_item",
        "parents": [
            {
                "control_type": "tree_item",
                "name": "清單 row 8",
                "bbox": [406, 270, 1330, 24],
            }
        ],
    }
    assert promote_efp_same_bbox_named_wrapper(grid) is False

    window = _unlabeled_textbox_wrapper_efp()
    window["parents"] = [
        {
            "control_type": "window",
            "name": "編輯電腦資產|Textbox|wm",
            "bbox": [215, 274, 1353, 21],
        }
    ]
    assert promote_efp_same_bbox_named_wrapper(window) is False


def test_promote_efp_same_bbox_named_wrapper_skips_open_combo_and_empty_name() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    combo = {
        "name": "",
        "value": "Lannie",
        "bbox": [215, 204, 1349, 21],
        "control_type": "combo_box",
        "parents": [
            {
                "control_type": "combo_box",
                "name": "保管人|ComboBox|txt_PC_Custodian",
                "bbox": [215, 204, 1349, 21],
            }
        ],
    }
    assert promote_efp_same_bbox_named_wrapper(combo) is False
    assert combo.get("name") == ""
    assert combo["value"] == "Lannie"

    unnamed = _unlabeled_textbox_wrapper_efp(name="")
    unnamed["parents"][0]["name"] = ""
    assert promote_efp_same_bbox_named_wrapper(unnamed) is False


def test_uia_text_element_at_point_promotes_same_bbox_wrapper(monkeypatch) -> None:
    import ctypes
    from src.recorder import uia_probe as uia_mod

    class _FakeOle32:
        def CoInitializeEx(self, _reserved, _coinit):
            return uia_mod._S_FALSE

        def CoCreateInstance(self, _clsid, _outer, _ctx, _iid, out_ptr):
            out_ptr._obj.value = 111
            return uia_mod._S_OK

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    monkeypatch.setattr(
        ctypes,
        "windll",
        type("W", (), {"ole32": _FakeOle32()})(),
        raising=False,
    )
    patch_package_global(monkeypatch, uia_mod, "_guid_from_string", lambda _s: ctypes.c_int(0))
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _ptr: None)
    leaf = ctypes.c_void_p(222)
    patch_package_global(monkeypatch, uia_mod, "_element_from_point", lambda _auto, _x, _y: leaf)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_promote_weak_efp_leaf_element_if_needed",
        lambda _a, el, _x, _y: el,
    )

    def fake_apply(out, _element, _automation=None):
        out.clear()
        out.update(_unlabeled_textbox_wrapper_efp())

    patch_package_global(monkeypatch, uia_mod, "_apply_efp_leaf_fields", fake_apply)
    hit = uia_mod._uia_text_element_at_point_impl(500, 285)
    assert hit == (
        "財產編號|Textbox|txt_PC_AssetSN",
        (215, 274, 1353, 21),
        "input",
        "財產編號|Textbox|txt_PC_AssetSN",
        "",
    )
