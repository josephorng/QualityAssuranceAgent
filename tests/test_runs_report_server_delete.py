"""Runs report server tests: run-folder and recording-event deletion endpoints."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.common.runs_report_server import (
    RunsReportServer,
    apply_recording_event_char_target,
    apply_recording_event_landmarks,
    delete_recording_event,
    delete_recording_events,
    delete_run_report_folder,
    ensure_runs_report_server,
    rerun_recording_event_yolo_ocr,
    resolve_deletable_run_folder,
    stop_runs_report_server,
    sync_recording_events,
    zip_run_report_to_bug_share,
)
from src.common.session_html import write_runs_index_html
from src.recorder.models import RecordedEvent
from runs_report_server_support import (
    _add_clicked_char,
    _make_recording_landmark_run,
    _make_recording_three_event_run,
    _make_recording_two_event_run,
    _make_report_run,
    _sample_dialog_window,
    _set_analysis_verification,
    _set_event_window_snapshot,
)


def test_resolve_deletable_run_folder_rejects_traversal(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_report_run(runs_root, "task_ok")

    with pytest.raises(ValueError):
        resolve_deletable_run_folder(runs_root, "../outside")
    with pytest.raises(ValueError):
        resolve_deletable_run_folder(runs_root, "task_ok/../task_ok")
    with pytest.raises(ValueError):
        resolve_deletable_run_folder(runs_root, "missing_task")


def test_delete_run_report_folder_removes_dir_and_rebuilds_index(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    keep = _make_report_run(runs_root, "task_keep")
    gone = _make_report_run(runs_root, "task_gone")
    write_runs_index_html(runs_root)

    deleted = delete_run_report_folder(runs_root, "task_gone")

    assert deleted.name == "task_gone"
    assert not gone.exists()
    assert keep.exists()
    index_html = (runs_root / "index.html").read_text(encoding="utf-8")
    assert "task_gone" not in index_html
    assert "task_keep" in index_html


def test_zip_run_report_to_bug_share_copies_archive(tmp_path: Path) -> None:
    import zipfile

    runs_root = tmp_path / "runs"
    share = tmp_path / "CUA-BUG"
    _make_report_run(runs_root, "task_bug_zip")

    dest = zip_run_report_to_bug_share(runs_root, "task_bug_zip", dest_dir=share)

    assert dest.parent == share
    assert dest.name.startswith("task_bug_zip_")
    assert dest.suffix == ".zip"
    assert dest.is_file()
    with zipfile.ZipFile(dest) as zf:
        names = zf.namelist()
    assert any(name.endswith("note.txt") for name in names)
    assert any("task_bug_zip" in name for name in names)
    assert (runs_root / "task_bug_zip").is_dir()


def test_runs_report_server_delete_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_report_run(runs_root, "task_http_delete")
    write_runs_index_html(runs_root)

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        req = urllib.request.Request(
            f"{base}/api/runs/task_http_delete/delete",
            method="POST",
            data=b"",
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["deleted"] == "task_http_delete"
        assert not (runs_root / "task_http_delete").exists()

        bad = urllib.request.Request(
            f"{base}/api/runs/not-a-real-run/delete",
            method="POST",
            data=b"",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad, timeout=5)
        assert exc_info.value.code == 400

        traversal = urllib.request.Request(
            f"{base}/api/runs/..%2Fsecret/delete",
            method="POST",
            data=b"",
        )
        with pytest.raises(urllib.error.HTTPError) as trav_info:
            urllib.request.urlopen(traversal, timeout=5)
        assert trav_info.value.code in {400, 404}
    finally:
        server.stop()


def test_runs_report_server_bug_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs_root = tmp_path / "runs"
    share = tmp_path / "CUA-BUG"
    _make_report_run(runs_root, "task_http_bug")
    write_runs_index_html(runs_root)

    monkeypatch.setattr(
        "src.common.runs_report_server.run_folders.BUG_REPORT_SHARE_DIR",
        share,
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        req = urllib.request.Request(
            f"{base}/api/runs/task_http_bug/bug",
            method="POST",
            data=b"",
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["run_id"] == "task_http_bug"
        copied = Path(payload["copied_to"])
        assert copied.is_file()
        assert copied.parent == share
        assert (runs_root / "task_http_bug").is_dir()
    finally:
        server.stop()


def test_ensure_runs_report_server_reuses_same_root(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    stop_runs_report_server()
    try:
        first = ensure_runs_report_server(runs_root)
        second = ensure_runs_report_server(runs_root)
        assert first is second
        assert first.is_running()
    finally:
        stop_runs_report_server()


def test_report_server_serves_sibling_recording_from_index_href(tmp_path: Path) -> None:
    """Index under runs/ links to ../recordings/...; serve from common parent."""
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    _make_recording_landmark_run(recordings_root, "demo_rec")
    write_runs_index_html(runs_root, recordings_root=recordings_root)
    index_html = (runs_root / "index.html").read_text(encoding="utf-8")
    assert 'href="../recordings/demo_rec/recording_steps.html"' in index_html

    stop_runs_report_server()
    try:
        server = ensure_runs_report_server(tmp_path)
        with urllib.request.urlopen(
            f"{server.base_url}/runs/index.html"
        ) as response:
            assert response.status == 200
            body = response.read().decode("utf-8")
            assert "demo_rec" in body
        with urllib.request.urlopen(
            f"{server.base_url}/recordings/demo_rec/recording_steps.html"
        ) as response:
            assert response.status == 200
            page = response.read().decode("utf-8")
            assert "demo_rec" in page
            assert "尚無錄製事件" in page or "instruction-group" in page or "錄製" in page
    finally:
        stop_runs_report_server()


def test_resolve_deletable_run_folder_finds_sibling_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    recording = recordings_root / "sibling_rec"
    recording.mkdir(parents=True)

    monkeypatch.setattr(
        "src.common.settings.resolve_runs_dir",
        lambda configured=None: runs_root.resolve(),
    )
    monkeypatch.setattr(
        "src.common.settings.resolve_recordings_dir",
        lambda configured=None: recordings_root.resolve(),
    )

    found = resolve_deletable_run_folder(tmp_path, "sibling_rec")
    assert found == recording.resolve()


def test_delete_aborted_recording_shell_from_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Index can delete start()-only recording folders that never finalized."""
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    orphan = recordings_root / "recording_aborted_shell"
    orphan.mkdir(parents=True)
    (orphan / "events").mkdir()
    (orphan / "screenshots").mkdir()
    (orphan / "record.log").write_text("recording started\n", encoding="utf-8")

    monkeypatch.setattr(
        "src.common.settings.resolve_runs_dir",
        lambda configured=None: runs_root.resolve(),
    )
    monkeypatch.setattr(
        "src.common.settings.resolve_recordings_dir",
        lambda configured=None: recordings_root.resolve(),
    )

    write_runs_index_html(runs_root, recordings_root=recordings_root, backfill=False)
    index_html = (runs_root / "index.html").read_text(encoding="utf-8")
    assert "recording_aborted_shell" in index_html
    assert "未完成" in index_html

    deleted = delete_run_report_folder(tmp_path, "recording_aborted_shell")

    assert deleted.name == "recording_aborted_shell"
    assert not orphan.exists()
    rebuilt = (runs_root / "index.html").read_text(encoding="utf-8")
    assert "recording_aborted_shell" not in rebuilt


def test_apply_recording_event_landmarks_persists_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_landmark_edit")

    result = apply_recording_event_landmarks(
        runs_root,
        "recording_landmark_edit",
        1,
        selected=[
            {"label": "「45 個項目」文字", "side": "lower_right"},
            {"label": "「已選取 2 個項目」文字", "side": "lower_left"},
        ],
    )

    expected = (
        "將滑鼠移到「搜尋」文字（在「45 個項目」文字的右下方、"
        "在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    assert result["instruction"] == expected
    assert result["rebuilt"] is False
    analysis = json.loads(
        (runs_root / "recording_landmark_edit" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["instruction"] == expected
    assert analysis["landmarks"]["selected"][0]["label"] == "「45 個項目」文字"
    report = json.loads(
        (runs_root / "recording_landmark_edit" / "report.json").read_text(encoding="utf-8")
    )
    assert report["instructions"] == [expected]
    html = (runs_root / "recording_landmark_edit" / "recording_steps.html").read_text(
        encoding="utf-8"
    )
    assert expected in html


def test_apply_recording_event_primary_target_reorders_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_primary_swap")

    result = apply_recording_event_landmarks(
        runs_root,
        "recording_primary_swap",
        1,
        selected=[
            {"label": "「搜尋」文字", "side": "upper_left"},
            {"label": "「已選取 2 個項目」文字", "side": "lower_left"},
        ],
        primary_index=2,
    )

    assert result["rebuilt"] is True
    assert result["instruction"].startswith("將滑鼠移到「45 個項目」文字")
    assert "並點擊滑鼠一下" in result["instruction"]
    assert "「搜尋」文字" in result["instruction"]
    assert "「已選取 2 個項目」文字" in result["instruction"]

    yolo = json.loads(
        (runs_root / "recording_primary_swap" / "yolo_ocr" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert yolo["candidates"][0]["text"] == "45 個項目"
    assert yolo["candidates"][1]["text"] == "搜尋"
    assert "[index 0] class=" in yolo["candidate_text"]
    assert "45 個項目" in yolo["candidate_text"]

    analysis = json.loads(
        (runs_root / "recording_primary_swap" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["instruction"] == result["instruction"]
    assert analysis["landmarks"]["primary_index"] == 0
    selected_labels = {item["label"] for item in analysis["landmarks"]["selected"]}
    assert "「45 個項目」文字" not in selected_labels


def test_apply_primary_honors_single_char_over_overlapping_icon(tmp_path: Path) -> None:
    """User-selected single-char text must win even when an icon shares the click."""
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_yes_vs_avatar")
    click_xy = [985, 532]
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": click_xy,
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    avatar_instruction = (
        "將滑鼠移到「頭像、使用者頭像」圖示，並點擊滑鼠一下。"
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": avatar_instruction,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "local_cursor": click_xy,
                "candidates": [
                    {
                        "bbox": [978, 525, 13, 13],
                        "center": click_xy,
                        "class_name": "element",
                        "text": "\ue02d",
                        "icons": [
                            {
                                "pua": "\ue02d",
                                "chinese_id": "頭像、使用者頭像",
                            }
                        ],
                    },
                    {
                        "bbox": [978, 525, 13, 13],
                        "center": click_xy,
                        "class_name": "text",
                        "text": "是",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = apply_recording_event_landmarks(
        runs_root,
        "recording_yes_vs_avatar",
        1,
        selected=[],
        primary_index=1,
    )

    assert result["rebuilt"] is True
    assert result["instruction"].startswith("將滑鼠移到「是」文字")
    assert "頭像" not in result["instruction"]

    yolo = json.loads(
        (run_root / "yolo_ocr" / "event_001.json").read_text(encoding="utf-8")
    )
    assert yolo["candidates"][0]["text"] == "是"
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == result["instruction"]


def test_apply_primary_index_zero_rebuilds_desynced_instruction(tmp_path: Path) -> None:
    """Applying the already-first candidate still rebuilds a stale instruction."""
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_primary_desync")
    click_xy = [985, 532]
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": click_xy,
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "將滑鼠移到「頭像、使用者頭像」圖示，並點擊滑鼠一下。",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "local_cursor": click_xy,
                "candidates": [
                    {
                        "bbox": [978, 525, 13, 13],
                        "center": click_xy,
                        "class_name": "text",
                        "text": "是",
                    },
                    {
                        "bbox": [978, 525, 13, 13],
                        "center": click_xy,
                        "class_name": "element",
                        "text": "\ue02d",
                        "icons": [
                            {
                                "pua": "\ue02d",
                                "chinese_id": "頭像、使用者頭像",
                            }
                        ],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = apply_recording_event_landmarks(
        runs_root,
        "recording_primary_desync",
        1,
        selected=[],
        primary_index=0,
    )

    assert result["rebuilt"] is True
    assert result["instruction"].startswith("將滑鼠移到「是」文字")
    assert "頭像" not in result["instruction"]


def test_apply_recording_event_char_target_rebuilds_parent_and_char(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_char_target")
    _add_clicked_char(run_root)

    enabled = apply_recording_event_char_target(
        runs_root,
        "recording_char_target",
        1,
        use_char_target=True,
    )
    expected_char = (
        "將滑鼠移到「搜尋」的「搜」字上（在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    assert enabled["instruction"] == expected_char
    assert enabled["use_char_target"] is True
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == expected_char
    assert analysis["use_char_target"] is True

    disabled = apply_recording_event_char_target(
        runs_root,
        "recording_char_target",
        1,
        use_char_target=False,
    )
    expected_parent = (
        "將滑鼠移到「搜尋」文字（在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    assert disabled["instruction"] == expected_parent
    assert disabled["use_char_target"] is False
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["use_char_target"] is False
    assert analysis["instruction"] == expected_parent


def test_apply_recording_event_primary_rebuild_skips_char_target_by_default(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_char_rebuild")
    yolo_path = run_root / "yolo_ocr" / "event_001.json"
    payload = json.loads(yolo_path.read_text(encoding="utf-8"))
    payload["candidates"][2]["clicked_char"] = "項"
    payload["candidates"][2]["clicked_char_index"] = 0
    yolo_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_landmarks(
        runs_root,
        "recording_char_rebuild",
        1,
        selected=[{"label": "「搜尋」文字", "side": "upper_left"}],
        primary_index=2,
    )
    assert result["rebuilt"] is True
    assert result["instruction"].startswith("將滑鼠移到「45 個項目」文字")
    assert "的「項」字上" not in result["instruction"]


def test_runs_report_server_char_target_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_http_char")
    _add_clicked_char(run_root)

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps({"use_char_target": True}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_char/events/1/char_target",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["use_char_target"] is True
        assert "「搜尋」的「搜」字上" in payload["instruction"]
    finally:
        server.stop()


def test_runs_report_server_landmarks_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_landmarks")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {
                "selected": [
                    {"label": "「45 個項目」文字", "side": "lower_right"},
                ]
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_landmarks/events/1/landmarks",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert "「45 個項目」文字的右下方" in payload["instruction"]
        assert "並點擊滑鼠一下" in payload["instruction"]
    finally:
        server.stop()


def test_rerun_recording_event_yolo_ocr_rebuilds_instruction(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_yolo_retry")
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [],
                "detection_count": 0,
                "yolo_error": "Triton infer timed out after 20s",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def fake_yolo(event, *, run_dir, persist_debug=True):
        del persist_debug
        payload = {
            "used_vision": True,
            "candidate_text": "搜尋",
            "candidates": [
                {
                    "bbox": [40, 40, 32, 16],
                    "center": [56, 48],
                    "class_name": "text",
                    "text": "搜尋",
                }
            ],
            "detection_count": 1,
            "local_cursor": (56, 48),
        }
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(
                {
                    "event_index": event.index,
                    "candidates": payload["candidates"],
                    "detection_count": 1,
                    "candidate_text": "搜尋",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return payload

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    result = rerun_recording_event_yolo_ocr(runs_root, "recording_yolo_retry", 1)
    assert "搜尋" in result["instruction"]
    assert result["candidate_count"] == 1
    analysis = json.loads((run_root / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert analysis["instruction"] == result["instruction"]
    assert analysis["vision"]["candidate_text"] == "搜尋"
    assert "landmarks" not in analysis
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "搜尋" in html


def test_rerun_recording_event_yolo_ocr_refreshes_yolo_ocr_fallback(
    tmp_path: Path, monkeypatch
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_yolo_twin_refresh")
    analysis_path = run_root / "analysis" / "event_001.json"
    existing = json.loads(analysis_path.read_text(encoding="utf-8"))
    existing["yolo_ocr_fallback"] = {
        "instruction": "（YOLO+OCR）將滑鼠移到「相機」圖示，並點擊滑鼠一下。",
        "tool_calls": [
            {
                "name": "move_mouse",
                "arguments": {"instruction": "（YOLO+OCR）「相機」圖示"},
            }
        ],
    }
    analysis_path.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")

    twin_candidates = [
        {
            "bbox": [40, 40, 14, 16],
            "center": [47, 48],
            "class_id": 1,
            "class_name": "element",
            "text": "\ue052",
            "icons": [{"pua": "\ue052", "chinese_id": "方框、矩形框線"}],
        }
    ]
    uia_candidates = [
        {
            "bbox": [30, 36, 100, 24],
            "center": [80, 48],
            "class_id": 0,
            "class_name": "text",
            "text": "工程部|2",
            "source": "uia_efp",
            "uia_control_type": "check_box",
        }
    ]

    def fake_yolo(event, *, run_dir, persist_debug=True):
        del persist_debug
        twin_vision = {
            "used_vision": True,
            "candidate_text": "[index 0] class=元素(Element) center=[47,48] w=14 h=16 icons=方框、矩形框線",
            "candidates": twin_candidates,
            "detection_count": 1,
            "local_cursor": (47, 48),
        }
        payload = {
            "used_vision": True,
            "vision_path": "uia",
            "candidate_text": "[index 0] class=文字(Text) center=[80,48] w=100 h=24 text='工程部|2'",
            "candidates": uia_candidates,
            "detection_count": 1,
            "local_cursor": (47, 48),
            "yolo_ocr_fallback_vision": twin_vision,
        }
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(
                {
                    "event_index": event.index,
                    "candidates": uia_candidates,
                    "detection_count": 1,
                    "candidate_text": payload["candidate_text"],
                    "yolo_ocr_fallback": twin_vision,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return payload

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    rerun_recording_event_yolo_ocr(runs_root, "recording_yolo_twin_refresh", 1)
    updated = json.loads(analysis_path.read_text(encoding="utf-8"))
    fb = updated.get("yolo_ocr_fallback") or {}
    assert "方框、矩形框線" in fb.get("instruction", "")
    assert "相機" not in fb.get("instruction", "")


def test_rerun_recording_event_yolo_ocr_raises_when_empty(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_yolo_empty")

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        lambda *args, **kwargs: {
            "used_vision": True,
            "candidates": [],
            "detection_count": 0,
            "yolo_error": "Triton infer timed out after 20s",
        },
    )
    with pytest.raises(RuntimeError, match="timed out"):
        rerun_recording_event_yolo_ocr(runs_root, "recording_yolo_empty", 1)


def test_runs_report_server_yolo_ocr_endpoint(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_yolo")

    monkeypatch.setattr(
        "src.common.runs_report_server.http_handler.rerun_recording_event_yolo_ocr",
        lambda *args, **kwargs: {
            "instruction": "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。",
            "detection_count": 4,
            "candidate_count": 4,
        },
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_yolo/events/1/yolo_ocr",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["candidate_count"] == 4
        assert "搜尋" in payload["instruction"]
    finally:
        server.stop()


def test_delete_recording_event_removes_files_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_delete_event")

    result = delete_recording_event(runs_root, "recording_delete_event", 1)

    assert result == {"event_index": 1, "remaining": 1}
    assert not (run_root / "events" / "event_001.json").exists()
    assert not (run_root / "analysis" / "event_001.json").exists()
    assert not (run_root / "screenshots" / "event_001.jpeg").exists()
    assert not (run_root / "yolo_ocr" / "event_001.json").exists()
    assert (run_root / "events" / "event_002.json").is_file()
    assert (run_root / "analysis" / "event_002.json").is_file()

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 1
    assert session["events"] == ["events/event_002.json"]

    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["recorded"] == 1
    assert report["processed"] == 1
    assert report["cached"] == 1
    assert report["instructions"] == ["點擊「確定」按鈕"]

    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "點擊「確定」按鈕" in html
    assert "點擊「搜尋」按鈕" not in html
    assert 'class="delete-instruction"' in html


def test_sync_recording_events_writes_survivors_and_purges_absorbed(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_sync_coalesce"
    (run_root / "events").mkdir(parents=True)
    (run_root / "screenshots").mkdir()
    for index in (1, 2, 3):
        shot = run_root / "screenshots" / f"event_{index:03d}.jpeg"
        shot.write_bytes(b"jpeg")
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-08-13T08:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [100, 200],
                    "button": "left",
                    "screenshot_path": str(shot),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-08-13T08:00:00+00:00",
                "stopped_at_utc": "2026-08-13T08:00:03+00:00",
                "event_count": 3,
                "events": [
                    "events/event_001.json",
                    "events/event_002.json",
                    "events/event_003.json",
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    survivors = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-08-13T08:00:01+00:00",
            kind="triple_click",
            cursor_xy=(100, 200),
            button="left",
            screenshot_path=str(run_root / "screenshots" / "event_001.jpeg"),
        )
    ]
    result = sync_recording_events(run_root, survivors)

    assert result == {"kept": 1, "purged": [2, 3], "remaining": 1}
    assert (run_root / "events" / "event_001.json").is_file()
    assert not (run_root / "events" / "event_002.json").exists()
    assert not (run_root / "events" / "event_003.json").exists()
    assert not (run_root / "screenshots" / "event_002.jpeg").exists()
    assert not (run_root / "screenshots" / "event_003.jpeg").exists()
    kept = json.loads((run_root / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert kept["kind"] == "triple_click"
    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 1
    assert session["events"] == ["events/event_001.json"]


def test_runs_report_server_event_delete_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_http_delete_event")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_delete_event/events/2/delete",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["event_index"] == 2
        assert payload["remaining"] == 1
        assert not (run_root / "events" / "event_002.json").exists()
        assert (run_root / "events" / "event_001.json").is_file()

        missing = urllib.request.Request(
            f"{base}/api/runs/recording_http_delete_event/events/2/delete",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(missing, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.stop()


def test_delete_recording_events_bulk_removes_files_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(runs_root, "recording_bulk_delete")

    result = delete_recording_events(runs_root, "recording_bulk_delete", [1, 3, 1])

    assert result == {
        "event_indices": [1, 3],
        "deleted": 2,
        "remaining": 1,
    }
    assert not (run_root / "events" / "event_001.json").exists()
    assert not (run_root / "events" / "event_003.json").exists()
    assert (run_root / "events" / "event_002.json").is_file()
    assert not (run_root / "screenshots" / "event_001.jpeg").exists()
    assert not (run_root / "screenshots" / "event_003.jpeg").exists()

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 1
    assert session["events"] == ["events/event_002.json"]

    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["recorded"] == 1
    assert report["instructions"] == ["點擊「確定」按鈕"]

    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "點擊「確定」按鈕" in html
    assert "點擊「搜尋」按鈕" not in html
    assert "點擊「取消」按鈕" not in html
    assert 'class="select-step"' in html
    assert 'class="bulk-delete-steps"' in html


def test_delete_recording_event_handoffs_verification_to_previous(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(runs_root, "recording_delete_handoff")
    _set_analysis_verification(
        run_root,
        1,
        expected_outcome="舊結果",
        use_expected_outcome=True,
        window_verify={"foreground": {"title": "Old", "class_name": "OldClass"}},
    )
    _set_analysis_verification(
        run_root,
        2,
        expected_outcome="對話框已關閉",
        use_expected_outcome=True,
        window_verify={
            "disappeared": [{"title": "Dialog", "class_name": "#32770"}],
            "foreground": {"title": "Main", "class_name": "MainClass"},
        },
        window_verify_disabled=["foreground"],
    )

    delete_recording_event(runs_root, "recording_delete_handoff", 2)

    previous = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert previous["instruction"] == "點擊「搜尋」按鈕"
    assert previous["expected_outcome"] == "對話框已關閉"
    assert previous["use_expected_outcome"] is True
    assert previous["window_verify"] == {
        "disappeared": [{"title": "Dialog", "class_name": "#32770"}],
        "foreground": {"title": "Main", "class_name": "MainClass"},
    }
    assert previous["window_verify_disabled"] == ["foreground"]
    assert "settle_after_seconds" not in previous
    assert not (run_root / "analysis" / "event_002.json").exists()


def test_delete_recording_event_does_not_copy_action_verify_fallback(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(
        runs_root, "recording_delete_no_scroll_fallback"
    )
    _set_analysis_verification(
        run_root,
        1,
        expected_outcome="",
        use_expected_outcome=False,
        window_verify={
            "foreground": {
                "class_name": "CabinetWClass",
                "title": "文件 - 檔案總管",
                "process_name": "explorer.exe",
            }
        },
    )
    _set_analysis_verification(
        run_root,
        2,
        expected_outcome="",
        use_expected_outcome=False,
        window_verify={
            "scroll": {"vertical": 100.0},
            "scroll_source": "scroll_pattern",
            "combo_value": "Option B",
            "focused": {"name": "Search", "value": "hello"},
            "ready": {"focused_name": "Search"},
            "clipboard": "copied",
        },
    )

    delete_recording_event(runs_root, "recording_delete_no_scroll_fallback", 2)

    previous = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    for key in ("scroll", "scroll_source", "combo_value", "focused", "ready", "clipboard"):
        assert key not in previous["window_verify"]
    assert previous["window_verify"]["foreground"]["title"] == "文件 - 檔案總管"


def test_delete_recording_event_does_not_copy_scroll_verify_recomputed_and_keeps_own(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(
        runs_root, "recording_delete_no_scroll_recomputed"
    )
    win = _sample_dialog_window()
    fg = {
        "class_name": win["class_name"],
        "title": win["title"],
        "process_name": win["process_name"],
    }
    _set_event_window_snapshot(
        run_root,
        1,
        windows_before=[],
        windows_after=[win],
        signals_before={
            "foreground": {
                "class_name": "Progman",
                "title": "Program Manager",
                "process_name": "explorer.exe",
            },
            "scroll": {"vertical": 0.0},
            "scroll_source": "scroll_pattern",
        },
        signals_after={
            "foreground": fg,
            "scroll": {"vertical": 25.0},
            "scroll_source": "scroll_pattern",
        },
    )
    _set_event_window_snapshot(
        run_root,
        2,
        windows_before=[win],
        windows_after=[win],
        signals_before={
            "foreground": fg,
            "scroll": {"vertical": 25.0},
            "scroll_source": "scroll_pattern",
        },
        signals_after={
            "foreground": fg,
            "scroll": {"vertical": 100.0},
            "scroll_source": "scroll_pattern",
        },
    )
    _set_analysis_verification(
        run_root,
        1,
        expected_outcome="",
        use_expected_outcome=False,
        window_verify={
            "scroll": {"vertical": 25.0},
            "scroll_source": "scroll_pattern",
        },
    )
    _set_analysis_verification(
        run_root,
        2,
        expected_outcome="",
        use_expected_outcome=False,
        window_verify={
            "scroll": {"vertical": 100.0},
            "scroll_source": "scroll_pattern",
        },
    )

    delete_recording_event(runs_root, "recording_delete_no_scroll_recomputed", 2)

    previous = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert previous["window_verify"]["scroll"] == {"vertical": 25.0}
    assert previous["window_verify"]["scroll_source"] == "scroll_pattern"


def test_delete_empty_verify_step_keeps_prior_appeared(tmp_path: Path) -> None:
    """Deleting a no-op middle step must not wipe the open-app appeared assert."""
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(
        runs_root, "recording_delete_keeps_appeared"
    )
    dialog = _sample_dialog_window()
    fg = {
        "class_name": dialog["class_name"],
        "title": dialog["title"],
        "process_name": dialog["process_name"],
    }
    appeared = {
        "class_name": dialog["class_name"],
        "title": dialog["title"],
        "process_name": dialog["process_name"],
    }
    _set_event_window_snapshot(
        run_root,
        1,
        windows_before=[],
        windows_after=[dialog],
        signals_before={
            "foreground": {
                "class_name": "Progman",
                "title": "Program Manager",
                "process_name": "explorer.exe",
            }
        },
        signals_after={"foreground": fg},
        signal_kind="double_click",
    )
    _set_event_window_snapshot(
        run_root,
        2,
        windows_before=[dialog],
        windows_after=[dialog],
        signals_before={"foreground": fg},
        signals_after={"foreground": fg},
        signal_kind="click",
    )
    _set_analysis_verification(
        run_root,
        1,
        expected_outcome=None,
        use_expected_outcome=False,
        window_verify={"appeared": [appeared]},
    )
    _set_analysis_verification(
        run_root,
        2,
        expected_outcome=None,
        use_expected_outcome=False,
        window_verify={},
    )

    delete_recording_event(runs_root, "recording_delete_keeps_appeared", 2)

    previous = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert previous["window_verify"] == {"appeared": [appeared]}
    assert not (run_root / "analysis" / "event_002.json").exists()


def test_delete_recording_events_consecutive_handoff_uses_last_deleted(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(
        runs_root, "recording_delete_consecutive_handoff"
    )
    _set_analysis_verification(
        run_root,
        1,
        expected_outcome="step1",
        use_expected_outcome=True,
        window_verify={"foreground": {"title": "One"}},
    )
    _set_analysis_verification(
        run_root,
        2,
        expected_outcome="step2",
        use_expected_outcome=True,
        window_verify={"foreground": {"title": "Two"}},
    )
    _set_analysis_verification(
        run_root,
        3,
        expected_outcome="step3 final",
        use_expected_outcome=False,
        window_verify={"appeared": [{"title": "Done"}]},
    )

    delete_recording_events(
        runs_root, "recording_delete_consecutive_handoff", [2, 3]
    )

    previous = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert previous["expected_outcome"] == "step3 final"
    assert previous["use_expected_outcome"] is False
    assert previous["window_verify"] == {"appeared": [{"title": "Done"}]}
    assert "window_verify_disabled" not in previous
    assert "settle_after_seconds" not in previous


def test_delete_recording_events_nonconsecutive_handoffs_each_run(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(
        runs_root, "recording_delete_split_handoff"
    )
    shot4 = run_root / "screenshots" / "event_004.jpeg"
    shot4.write_bytes(b"\xff\xd8\xff\xd9")
    (run_root / "events" / "event_004.json").write_text(
        json.dumps(
            {
                "index": 4,
                "timestamp_utc": "2026-07-21T04:00:04+00:00",
                "kind": "click",
                "cursor_xy": [40, 50],
                "screenshot_path": str(shot4),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_004.json").write_text(
        json.dumps(
            {"event_index": 4, "instruction": "點擊「完成」按鈕"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    session["event_count"] = 4
    session["events"] = [
        "events/event_001.json",
        "events/event_002.json",
        "events/event_003.json",
        "events/event_004.json",
    ]
    (run_root / "session.json").write_text(
        json.dumps(session, ensure_ascii=False), encoding="utf-8"
    )
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    report["recorded"] = 4
    report["processed"] = 4
    report["cached"] = 4
    report["instructions"] = [
        "點擊「搜尋」按鈕",
        "點擊「確定」按鈕",
        "點擊「取消」按鈕",
        "點擊「完成」按鈕",
    ]
    (run_root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )

    _set_analysis_verification(
        run_root,
        2,
        expected_outcome="from-2",
        use_expected_outcome=True,
        window_verify={"foreground": {"title": "Two"}},
    )
    _set_analysis_verification(
        run_root,
        4,
        expected_outcome="from-4",
        use_expected_outcome=True,
        window_verify={"foreground": {"title": "Four"}},
        window_verify_disabled=["foreground"],
    )

    delete_recording_events(runs_root, "recording_delete_split_handoff", [2, 4])

    step1 = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    step3 = json.loads(
        (run_root / "analysis" / "event_003.json").read_text(encoding="utf-8")
    )
    assert step1["expected_outcome"] == "from-2"
    assert step1["window_verify"] == {"foreground": {"title": "Two"}}
    assert step3["expected_outcome"] == "from-4"
    assert step3["window_verify"] == {"foreground": {"title": "Four"}}
    assert step3["window_verify_disabled"] == ["foreground"]


def test_runs_report_server_events_bulk_delete_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_three_event_run(runs_root, "recording_http_bulk_delete")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_bulk_delete/events/delete",
            method="POST",
            data=json.dumps({"event_indices": [1, 3]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["deleted"] == 2
        assert payload["remaining"] == 1
        assert payload["event_indices"] == [1, 3]
        assert (run_root / "events" / "event_002.json").is_file()
        assert not (run_root / "events" / "event_001.json").exists()

        bad = urllib.request.Request(
            f"{base}/api/runs/recording_http_bulk_delete/events/delete",
            method="POST",
            data=json.dumps({"event_indices": [9]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.stop()
