"""UIA probe tests: control type sets, find-by-name/path, bring-into-view, and element boxes."""

from __future__ import annotations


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
    control_type_token_from_id,
    element_from_point_name_value,
    is_child_hosting_container_control_type,
    control_type_id_from_token,
    _bring_uia_named_element_into_view_impl,
    _unique_data_item_hit_by_value,
    _find_uia_leaf_by_efp_path_impl,
    _resolve_ancestor_scope_element,
    uia_value_matches,
    find_uia_data_item_by_name,
    find_uia_elements_by_name,
    merge_nested_element_boxes,
    snapshot_efp_label_covered,
    snapshot_uia_screen,
    summarize_findall_timing,
    uia_snapshot_covers_efp_at_point,
    uia_snapshot_has_rich_labels,
    usable_covering_snapshot_text_labels,
)
from package_patch import patch_package_global
from uia_probe_support import (
    _LIVE_PAGE_10_URL,
    _LIVE_PAGE_8_URL,
    _OPEN_CUSTODIAN_PARENTS,
    _OPEN_OU_PARENTS,
    _RECORDED_PAGE_10_URL,
)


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
