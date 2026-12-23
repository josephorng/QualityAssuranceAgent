from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.common.runs_report_server import (
    RunsReportServer,
    add_recording_event,
    apply_recording_event_char_target,
    apply_recording_event_expected_outcome,
    apply_recording_event_instruction,
    apply_recording_event_landmarks,
    apply_recording_event_step_fail_policy,
    apply_recording_event_text,
    apply_recording_event_verify_conditions,
    apply_recording_verifications,
    delete_recording_event,
    delete_recording_events,
    delete_run_report_folder,
    ensure_runs_report_server,
    pick_recording_event_target,
    rebuild_recording_html_report,
    rename_recording_folder,
    rerun_recording_event_yolo_ocr,
    resolve_deletable_run_folder,
    stop_runs_report_server,
    sync_recording_events,
    zip_run_report_to_bug_share,
)
from src.common.script_helper import collect_recording_script_text
from src.common.session_html import write_runs_index_html
from src.recorder.models import RecordedEvent


def _make_report_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (run_root / "report.json").write_text(
        json.dumps({"script_name": f"{name}.txt", "session_end_reason": "completed"}),
        encoding="utf-8",
    )
    (run_root / "note.txt").write_text("bug payload", encoding="utf-8")
    return run_root


def _make_recording_landmark_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "yolo_ocr").mkdir()
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    instruction = (
        "將滑鼠移到「搜尋」文字（在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instruction,
                "wait_instruction": "等待 2 秒",
                "expected_outcome": "搜尋結果已顯示",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "recorded": 1,
                "instructions": ["等待 2 秒", instruction],
                "expected_outcomes": [None, "搜尋結果已顯示"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [
                    {
                        "bbox": [40, 40, 20, 20],
                        "center": [50, 50],
                        "class_name": "text",
                        "text": "搜尋",
                    },
                    {
                        "bbox": [10, 90, 80, 14],
                        "center": [50, 97],
                        "class_name": "text",
                        "text": "已選取 2 個項目",
                    },
                    {
                        "bbox": [90, 90, 50, 14],
                        "center": [115, 97],
                        "class_name": "text",
                        "text": "45 個項目",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps({"run_id": name, "event_count": 1}),
        encoding="utf-8",
    )
    return run_root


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


def _add_clicked_char(run_root: Path, *, char: str = "搜", index: int = 0) -> None:
    yolo_path = run_root / "yolo_ocr" / "event_001.json"
    payload = json.loads(yolo_path.read_text(encoding="utf-8"))
    payload["candidates"][0]["clicked_char"] = char
    payload["candidates"][0]["clicked_char_index"] = index
    yolo_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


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


def _make_recording_two_event_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "screenshots").mkdir()
    (run_root / "yolo_ocr").mkdir()

    shot1 = run_root / "screenshots" / "event_001.jpeg"
    shot2 = run_root / "screenshots" / "event_002.jpeg"
    shot1.write_bytes(b"\xff\xd8\xff\xd9")
    shot2.write_bytes(b"\xff\xd8\xff\xd9")

    for index, instruction in (
        (1, "點擊「搜尋」按鈕"),
        (2, "點擊「確定」按鈕"),
    ):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(run_root / "screenshots" / f"event_{index:03d}.jpeg"),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {"event_index": index, "instruction": instruction},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "yolo_ocr" / f"event_{index:03d}.json").write_text(
            json.dumps({"event_index": index, "candidates": []}, ensure_ascii=False),
            encoding="utf-8",
        )

    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "recorded": 2,
                "processed": 2,
                "cached": 2,
                "instructions": ["點擊「搜尋」按鈕", "點擊「確定」按鈕"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_root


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


def _make_recording_three_event_run(runs_root: Path, name: str) -> Path:
    run_root = _make_recording_two_event_run(runs_root, name)
    shot3 = run_root / "screenshots" / "event_003.jpeg"
    shot3.write_bytes(b"\xff\xd8\xff\xd9")
    (run_root / "events" / "event_003.json").write_text(
        json.dumps(
            {
                "index": 3,
                "timestamp_utc": "2026-07-21T04:00:03+00:00",
                "kind": "click",
                "cursor_xy": [30, 40],
                "screenshot_path": str(shot3),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_003.json").write_text(
        json.dumps(
            {"event_index": 3, "instruction": "點擊「取消」按鈕"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_003.json").write_text(
        json.dumps({"event_index": 3, "candidates": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    session["event_count"] = 3
    session["events"] = [
        "events/event_001.json",
        "events/event_002.json",
        "events/event_003.json",
    ]
    (run_root / "session.json").write_text(
        json.dumps(session, ensure_ascii=False),
        encoding="utf-8",
    )
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    report["recorded"] = 3
    report["processed"] = 3
    report["cached"] = 3
    report["instructions"] = [
        "點擊「搜尋」按鈕",
        "點擊「確定」按鈕",
        "點擊「取消」按鈕",
    ]
    (run_root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False),
        encoding="utf-8",
    )
    return run_root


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


def _set_analysis_verification(
    run_root: Path,
    event_index: int,
    *,
    expected_outcome: str | None,
    use_expected_outcome: bool,
    window_verify: dict,
    window_verify_disabled: list[str] | None = None,
) -> None:
    path = run_root / "analysis" / f"event_{event_index:03d}.json"
    analysis = json.loads(path.read_text(encoding="utf-8"))
    if expected_outcome is None:
        analysis.pop("expected_outcome", None)
    else:
        analysis["expected_outcome"] = expected_outcome
    analysis["use_expected_outcome"] = use_expected_outcome
    analysis["window_verify"] = window_verify
    if window_verify_disabled:
        analysis["window_verify_disabled"] = window_verify_disabled
    else:
        analysis.pop("window_verify_disabled", None)
    analysis.pop("settle_after_seconds", None)
    path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")


def _set_event_window_snapshot(
    run_root: Path,
    event_index: int,
    *,
    windows_before: list[dict],
    windows_after: list[dict],
    signals_before: dict | None = None,
    signals_after: dict | None = None,
    signal_kind: str = "click",
) -> None:
    path = run_root / "events" / f"event_{event_index:03d}.json"
    event = json.loads(path.read_text(encoding="utf-8"))
    debug: dict = {
        "windows_before": windows_before,
        "windows_after": windows_after,
        "signal_kind": signal_kind,
    }
    if signals_before is not None:
        debug["signals_before"] = signals_before
    if signals_after is not None:
        debug["signals_after"] = signals_after
    event["window_snapshot_debug"] = debug
    path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")


def _sample_dialog_window(
    *,
    hwnd: int = 42,
    title: str = "登入系統",
    class_name: str = "WindowsForms10.Window.8.app.0.x",
    process_name: str = "WM7Ldr.exe",
) -> dict:
    return {
        "hwnd": hwnd,
        "title": title,
        "pid": 1,
        "left": 10,
        "top": 10,
        "width": 200,
        "height": 100,
        "is_minimized": False,
        "is_maximized": False,
        "class_name": class_name,
        "process_name": process_name,
    }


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


def _make_recording_text_input_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "wrong ocr",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    instruction = "輸入「wrong ocr」"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instruction,
                "wait_instruction": "等待 2 秒",
                "text_resolution": {
                    "recorded_text": "wrng",
                    "resolved_text": "wrong ocr",
                    "source": "ocr",
                    "reason": "vision-first OCR",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "recorded": 1,
                "instructions": ["等待 2 秒", instruction],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_root


def test_apply_recording_event_text_persists_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_text_edit")

    result = apply_recording_event_text(
        runs_root,
        "recording_text_edit",
        1,
        text="  正確文字  ",
    )

    assert result == {
        "text": "正確文字",
        "instruction": "輸入「正確文字」",
        "source": None,
    }
    event = json.loads(
        (runs_root / "recording_text_edit" / "events" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert event["text"] == "正確文字"
    analysis = json.loads(
        (runs_root / "recording_text_edit" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["instruction"] == "輸入「正確文字」"
    assert analysis["text_resolution"]["resolved_text"] == "正確文字"
    assert analysis["text_resolution"]["source"] == "user"
    assert analysis["text_resolution"]["recorded_text"] == "wrng"
    report = json.loads(
        (runs_root / "recording_text_edit" / "report.json").read_text(encoding="utf-8")
    )
    assert report["instructions"] == ["輸入「正確文字」"]
    html = (runs_root / "recording_text_edit" / "recording_steps.html").read_text(
        encoding="utf-8"
    )
    assert 'value="正確文字"' in html
    assert "輸入「正確文字」" in html


def test_apply_recording_event_text_updates_selected_ocr_choice(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_text_ocr_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["ocr_text"] = "wrong ocr"
    analysis["text_resolution"]["ocr_options"] = ["wrong ocr", "搜尋"]
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    result = apply_recording_event_text(
        runs_root,
        "recording_text_ocr_edit",
        1,
        text="正確文字",
        source="ocr",
        choice_text="wrong ocr",
    )

    assert result["source"] == "ocr"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert analysis["text_resolution"]["ocr_text"] == "正確文字"
    assert analysis["text_resolution"]["ocr_options"] == ["正確文字", "搜尋"]
    assert analysis["text_resolution"]["recorded_text"] == "wrng"
    assert analysis["text_resolution"]["resolved_text"] == "正確文字"
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "OCR：正確文字" in html
    assert "鍵盤：wrng" in html
    assert 'data-selected-source="ocr"' in html


def test_apply_recording_event_text_updates_selected_recorded_choice(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_text_kb_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["source"] = "recorded"
    analysis["text_resolution"]["resolved_text"] = "wrng"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    result = apply_recording_event_text(
        runs_root,
        "recording_text_kb_edit",
        1,
        text="fixed typed",
        source="recorded",
    )

    assert result["source"] == "recorded"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert analysis["text_resolution"]["recorded_text"] == "fixed typed"
    assert analysis["text_resolution"]["resolved_text"] == "fixed typed"
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "鍵盤：fixed typed" in html
    assert 'data-selected-source="recorded"' in html


def test_apply_recording_event_text_rejects_non_text_input(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_click_no_text")

    with pytest.raises(ValueError, match="typed-text"):
        apply_recording_event_text(
            runs_root,
            "recording_click_no_text",
            1,
            text="nope",
        )


def test_apply_recording_event_text_rejects_empty(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_text_empty")

    with pytest.raises(ValueError, match="empty"):
        apply_recording_event_text(
            runs_root,
            "recording_text_empty",
            1,
            text="   ",
        )


def test_runs_report_server_text_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_http_text")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps({"text": "fixed value"}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_text/events/1/text",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["text"] == "fixed value"
        assert payload["instruction"] == "輸入「fixed value」"
        assert payload.get("source") is None
    finally:
        server.stop()


def test_runs_report_server_text_endpoint_with_source(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_http_text_source")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["ocr_text"] = "wrong ocr"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {"text": "fixed value", "source": "ocr", "choice_text": "wrong ocr"},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_text_source/events/1/text",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["source"] == "ocr"
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        assert analysis["text_resolution"]["ocr_text"] == "fixed value"
    finally:
        server.stop()


def test_apply_recording_event_step_fail_policy_persists_and_rejects_both(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_fail_policy")

    skip = apply_recording_event_step_fail_policy(
        runs_root,
        "recording_fail_policy",
        1,
        skip_on_fail=True,
        continue_only_on_fail=False,
    )
    assert skip == {"skip_on_fail": True, "continue_only_on_fail": False}
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["skip_on_fail"] is True
    assert analysis["continue_only_on_fail"] is False
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'class="skip-on-fail"' in html
    assert "失敗可跳過" in html
    assert "失敗才繼續" in html

    cont = apply_recording_event_step_fail_policy(
        runs_root,
        "recording_fail_policy",
        1,
        skip_on_fail=False,
        continue_only_on_fail=True,
    )
    assert cont == {"skip_on_fail": False, "continue_only_on_fail": True}
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["skip_on_fail"] is False
    assert analysis["continue_only_on_fail"] is True

    with pytest.raises(ValueError, match="mutually exclusive"):
        apply_recording_event_step_fail_policy(
            runs_root,
            "recording_fail_policy",
            1,
            skip_on_fail=True,
            continue_only_on_fail=True,
        )


def test_apply_recording_event_expected_outcome_persists_and_rebuilds(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_outcome_edit")

    result = apply_recording_event_expected_outcome(
        runs_root,
        "recording_outcome_edit",
        1,
        expected_outcome="  對話框已開啟  ",
    )

    assert result == {"expected_outcome": "對話框已開啟", "use_expected_outcome": True}
    analysis = json.loads(
        (runs_root / "recording_outcome_edit" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["expected_outcome"] == "對話框已開啟"
    report = json.loads(
        (runs_root / "recording_outcome_edit" / "report.json").read_text(encoding="utf-8")
    )
    assert report["expected_outcomes"] == ["對話框已開啟"]
    html = (runs_root / "recording_outcome_edit" / "recording_steps.html").read_text(
        encoding="utf-8"
    )
    assert 'class="expected-outcome-input"' in html
    assert "對話框已開啟" in html
    assert 'data-expected-outcome="對話框已開啟"' in html


def test_apply_recording_event_verify_conditions_persists_unchecked(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_toggle")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "disappeared": [
            {"title": "快顯主機", "class_name": "Popup", "process_name": "explorer.exe"},
            {"title": "檔案總管", "class_name": "CabinetWClass", "process_name": "explorer.exe"},
        ],
        "clipboard": "copied",
    }
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_toggle",
        1,
        disabled=["disappeared:0", "clipboard"],
    )

    assert result == {"disabled": ["clipboard", "disappeared:0"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["clipboard", "disappeared:0"]
    assert len(saved["window_verify"]["disappeared"]) == 2
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'data-verify-key="disappeared" data-verify-index="0">' in html
    assert 'data-verify-key="disappeared" data-verify-index="1" checked' in html
    assert 'data-verify-key="clipboard">' in html

    cleared = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_toggle",
        1,
        disabled=[],
    )
    assert cleared == {"disabled": []}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert "window_verify_disabled" not in saved
    with pytest.raises(ValueError):
        apply_recording_event_verify_conditions(
            runs_root,
            "recording_verify_toggle",
            1,
            disabled=["disappeared"],
        )


def test_apply_recording_event_verify_conditions_toggles_scroll_and_combo(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_scroll_combo")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "scroll": 28.0,
        "combo_value": "非隨插即用驅動程式",
    }
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_scroll_combo",
        1,
        disabled=["combo_value"],
    )

    assert result == {"disabled": ["combo_value"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["combo_value"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "捲動位置" in html
    assert "28.0%" in html
    assert 'data-verify-key="scroll" checked' in html
    assert "下拉選單值" in html
    assert "非隨插即用驅動程式" in html
    assert 'data-verify-key="combo_value">' in html


def test_apply_recording_event_verify_conditions_allows_tool_args_click_window(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_click_window")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "foreground": {
            "title": "神網7",
            "class_name": "WinForms",
            "process_name": "WM7Ldr.exe",
        }
    }
    analysis["tool_calls"] = [
        {
            "name": "move_mouse",
            "arguments": {
                "instruction": "「確定」文字",
                "click_window": {
                    "title": "神網7",
                    "class_name": "WinForms",
                    "process_name": "WM7Ldr.exe",
                },
            },
        }
    ]
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_click_window",
        1,
        disabled=["click_window"],
    )

    assert result == {"disabled": ["click_window"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["click_window"]
    assert "click_window" not in saved["window_verify"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'data-verify-key="click_window">' in html
    assert 'data-verify-key="foreground" checked' in html


def test_apply_recording_verifications_toggles_every_step(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "recording_verify_all"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    for index, enabled in ((1, True), (2, False)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T12:00:0{index}+00:00",
                    "kind": "click",
                    "screenshot_path": "",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        analysis: dict = {
            "event_index": index,
            "instruction": f"步驟 {index}",
            "expected_outcome": f"結果 {index}",
            "use_expected_outcome": enabled,
            "window_verify": {
                "disappeared": [
                    {
                        "title": "快顯",
                        "class_name": "Popup",
                        "process_name": "explorer.exe",
                    }
                ],
                "clipboard": "copied",
            },
        }
        if index == 2:
            analysis["window_verify_disabled"] = ["clipboard"]
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(analysis, ensure_ascii=False),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": "recording_verify_all",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "instructions": ["步驟 1", "步驟 2"],
                "expected_outcomes": ["結果 1", None],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = apply_recording_verifications(
        runs_root,
        "recording_verify_all",
        enabled=False,
    )

    assert result == {"enabled": False, "updated": 2}
    for index in (1, 2):
        saved = json.loads(
            (run_root / "analysis" / f"event_{index:03d}.json").read_text(encoding="utf-8")
        )
        assert saved["use_expected_outcome"] is False
        assert saved["expected_outcome"] == f"結果 {index}"
        assert saved["window_verify_disabled"] == ["clipboard", "disappeared:0"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["expected_outcomes"] == [None, None]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'class="verify-all-steps"' in html
    for event_id in ("event-1", "event-2"):
        section = html.split(f'id="{event_id}"', 1)[1].split('id="event-', 1)[0]
        assert 'class="use-expected-outcome"' in section
        assert 'class="use-expected-outcome" checked' not in section
        assert 'data-verify-key="clipboard" checked' not in section
        assert 'data-verify-key="disappeared" data-verify-index="0" checked' not in section
        assert 'data-verify-key="expected_outcome" checked' not in section

    turned_on = apply_recording_verifications(
        runs_root,
        "recording_verify_all",
        enabled=True,
    )
    assert turned_on == {"enabled": True, "updated": 2}
    saved = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert saved["use_expected_outcome"] is True
    assert saved["expected_outcome"] == "結果 1"
    assert "window_verify_disabled" not in saved
    with pytest.raises(ValueError):
        apply_recording_verifications(
            runs_root,
            "recording_verify_all",
            enabled="no",
        )


def test_apply_recording_event_expected_outcome_clears_when_empty(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_outcome_clear")

    result = apply_recording_event_expected_outcome(
        runs_root,
        "recording_outcome_clear",
        1,
        expected_outcome="   ",
    )

    assert result == {"expected_outcome": None, "use_expected_outcome": False}
    analysis = json.loads(
        (runs_root / "recording_outcome_clear" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["expected_outcome"] is None
    report = json.loads(
        (runs_root / "recording_outcome_clear" / "report.json").read_text(encoding="utf-8")
    )
    assert report["expected_outcomes"] == [None]


def test_runs_report_server_expected_outcome_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_outcome")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {"expected_outcome": "畫面已更新"},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_outcome/events/1/expected_outcome",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["expected_outcome"] == "畫面已更新"
    finally:
        server.stop()


def test_add_recording_event_appends_wait_text_and_manual(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_append")

    wait_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="wait",
        duration_seconds=3,
    )
    assert wait_result["event_index"] == 3
    assert wait_result["remaining"] == 3
    assert wait_result["instruction"] == "等待 3 秒"

    text_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="text_input",
        text="  hello  ",
    )
    assert text_result["event_index"] == 4
    assert text_result["instruction"] == "輸入「hello」"

    manual_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="manual",
        instruction="確認視窗已開啟",
        expected_outcome="  對話框出現  ",
    )
    assert manual_result["event_index"] == 5
    assert manual_result["instruction"] == "確認視窗已開啟"

    condition_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="condition",
        text="「取代目的地中的檔案」文字",
        presence="has",
        then_action="點擊「取代目的地中的檔案」文字",
    )
    assert condition_result["event_index"] == 6
    assert (
        condition_result["instruction"]
        == "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字"
    )

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 6
    assert session["events"] == [
        "events/event_001.json",
        "events/event_002.json",
        "events/event_003.json",
        "events/event_004.json",
        "events/event_005.json",
        "events/event_006.json",
    ]

    wait_event = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert wait_event["kind"] == "wait"
    assert wait_event["duration_seconds"] == 3.0
    wait_analysis = json.loads(
        (run_root / "analysis" / "event_003.json").read_text(encoding="utf-8")
    )
    assert wait_analysis["instruction"] == "等待 3 秒"

    text_event = json.loads((run_root / "events" / "event_004.json").read_text(encoding="utf-8"))
    assert text_event["kind"] == "text_input"
    assert text_event["text"] == "hello"

    manual_analysis = json.loads(
        (run_root / "analysis" / "event_005.json").read_text(encoding="utf-8")
    )
    assert manual_analysis["expected_outcome"] == "對話框出現"

    condition_event = json.loads(
        (run_root / "events" / "event_006.json").read_text(encoding="utf-8")
    )
    assert condition_event["kind"] == "condition"
    assert condition_event["text"] == "「取代目的地中的檔案」文字"
    assert condition_event["presence"] == "has"
    assert condition_event["then_action"] == "點擊「取代目的地中的檔案」文字"

    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "點擊「確定」按鈕",
        "等待 3 秒",
        "輸入「hello」",
        "確認視窗已開啟",
        "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "等待 3 秒" in html
    assert "輸入「hello」" in html
    assert "確認視窗已開啟" in html
    assert "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字" in html
    assert "條件" in html
    assert 'value="condition"' in html
    assert 'id="add-step-dialog"' in html
    assert (run_root / "screenshots" / "event_003.jpeg").is_file()


def test_add_recording_event_condition_missing_without_then(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_condition")

    result = add_recording_event(
        runs_root,
        "recording_add_condition",
        kind="condition",
        text="「載入中」文字",
        presence="missing",
    )
    assert result["instruction"] == "如果畫面上沒有「載入中」文字"

    event = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert event["kind"] == "condition"
    assert event["presence"] == "missing"
    assert "then_action" not in event

    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "如果畫面上沒有「載入中」文字" in html
    assert "畫面上沒有" in html
    assert 'data-kind="condition"' in html


def test_add_recording_event_inserts_between_without_renumbering(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_insert")

    result = add_recording_event(
        runs_root,
        "recording_add_insert",
        kind="wait",
        after_event_index=1,
        duration_seconds=2,
    )
    assert result["event_index"] == 3

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["events"] == [
        "events/event_001.json",
        "events/event_003.json",
        "events/event_002.json",
    ]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "等待 2 秒",
        "點擊「確定」按鈕",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    first = html.split('data-event-index="1"', 1)[1]
    wait_at = first.index('data-event-index="3"')
    second_at = first.index('data-event-index="2"')
    assert wait_at < second_at
    number_after_wait = first[wait_at:].split('instruction-number">', 1)[1][:2]
    assert number_after_wait == "2."
    assert '<span class="instruction-number">1.</span>' in html
    assert 'id="event-3"' in html


def test_add_recording_event_wait_clears_virtual_wait_instruction(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_wait_clear")
    analysis_path = run_root / "analysis" / "event_002.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["wait_instruction"] = "等待 11 秒"
    analysis["elapsed_since_previous_seconds"] = 10.25
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = add_recording_event(
        runs_root,
        "recording_add_wait_clear",
        kind="wait",
        after_event_index=1,
        duration_seconds=11,
    )
    assert result["instruction"] == "等待 11 秒"

    cleared = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert "wait_instruction" not in cleared
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "等待 11 秒",
        "點擊「確定」按鈕",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert html.count('data-kind="wait"') == 1
    wait_group = html.split('data-kind="wait"', 1)[1].split("</details>", 1)[0]
    assert "等待 11 秒" in wait_group
    assert 'data-instruction="等待 11 秒"' in wait_group


def test_delete_recording_event_preserves_custom_session_order(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_then_delete")
    add_recording_event(
        runs_root,
        "recording_add_then_delete",
        kind="manual",
        after_event_index=1,
        instruction="中間步驟",
    )

    result = delete_recording_event(runs_root, "recording_add_then_delete", 1)
    assert result["remaining"] == 2

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["events"] == ["events/event_003.json", "events/event_002.json"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == ["中間步驟", "點擊「確定」按鈕"]


def test_add_recording_event_rejects_unknown_kind_and_empty_instruction(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_two_event_run(runs_root, "recording_add_reject")

    with pytest.raises(ValueError, match="unknown kind"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="drag",
            instruction="nope",
        )
    with pytest.raises(ValueError, match="instruction is empty"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="click",
            instruction="   ",
        )
    with pytest.raises(ValueError, match="instruction is empty"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="manual",
        )


def test_apply_recording_event_instruction_persists(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_edit_instruction")
    # Seed an old cache entry for the previous instruction text.
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「搜尋」按鈕",
                "tool_calls": [
                    {
                        "name": "move_mouse",
                        "arguments": {"instruction": "點擊「搜尋」按鈕"},
                    },
                    {
                        "name": "click",
                        "arguments": {
                            "button": "left",
                            "clicks": 1,
                            "instruction": "點擊「搜尋」按鈕",
                        },
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from src.recorder.compile_tool_calls import rebuild_recording_instruction_tool_cache

    rebuild_recording_instruction_tool_cache(run_root)

    result = apply_recording_event_instruction(
        runs_root,
        "recording_edit_instruction",
        1,
        instruction="  點擊「新目標」  ",
    )
    assert result == {
        "instruction": "點擊「新目標」",
        "use_char_target": False,
    }
    analysis = json.loads((run_root / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert analysis["instruction"] == "點擊「新目標」"
    assert [c["name"] for c in analysis["tool_calls"]] == ["move_mouse", "click"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"][0] == "點擊「新目標」"
    cache = json.loads((run_root / "instruction_tool_cache.json").read_text(encoding="utf-8"))
    assert "點擊「搜尋」按鈕" not in cache["entries"]
    assert "點擊「新目標」" in cache["entries"]
    assert cache["entries"]["點擊「新目標」"]["tool_calls"] == analysis["tool_calls"]


def test_runs_report_server_add_event_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_http_add")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {
                "kind": "wait",
                "after_event_index": 1,
                "duration_seconds": 4,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_add/events/add",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["event_index"] == 3
        assert payload["instruction"] == "等待 4 秒"
        session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
        assert session["events"] == [
            "events/event_001.json",
            "events/event_003.json",
            "events/event_002.json",
        ]

        bad = urllib.request.Request(
            f"{base}/api/runs/recording_http_add/events/add",
            method="POST",
            data=json.dumps({"kind": "nope"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.stop()


def test_apply_instruction_updates_collected_script_text(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_script_apply")
    result = apply_recording_event_instruction(
        runs_root,
        "recording_script_apply",
        1,
        instruction="點擊「新目標」",
    )
    assert result["instruction"] == "點擊「新目標」"
    script = collect_recording_script_text(run_root)
    assert "等待 2 秒" not in script
    assert "點擊「新目標」" in script
    assert "# expected_outcome: 搜尋結果已顯示" in script
    assert not (run_root / "script.txt").exists()


def test_rename_recording_folder_moves_and_rejects_illegal(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_to_rename")
    (run_root / "recording_steps.html").write_text("<html></html>", encoding="utf-8")

    result = rename_recording_folder(runs_root, "recording_to_rename", "開啟神網")
    assert result == {"old_id": "recording_to_rename", "new_id": "開啟神網"}
    assert not (runs_root / "recording_to_rename").exists()
    assert (runs_root / "開啟神網" / "session.json").is_file()
    assert (runs_root / "開啟神網" / "recording_steps.html").is_file()

    with pytest.raises(ValueError, match="invalid"):
        rename_recording_folder(runs_root, "開啟神網", "bad/name")
    with pytest.raises(ValueError, match="already exists"):
        _make_recording_landmark_run(runs_root, "other")
        rename_recording_folder(runs_root, "開啟神網", "other")


def test_rebuild_recording_html_report_rewrites_page(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_rebuild_html")
    stale = run_root / "recording_steps.html"
    stale.write_text("<html>stale</html>", encoding="utf-8")

    result = rebuild_recording_html_report(runs_root, "recording_rebuild_html")
    assert result == {"html": "recording_steps.html"}
    html = stale.read_text(encoding="utf-8")
    assert "stale" not in html
    assert 'class="rebuild-page"' in html
    assert "重新產生報告" in html
    assert 'class="delete-page"' in html
    assert html.index('class="rebuild-page"') < html.index('class="delete-page"')

    with pytest.raises(ValueError, match="run folder not found"):
        rebuild_recording_html_report(runs_root, "missing_recording")
    report_only = runs_root / "task_session_only"
    report_only.mkdir(parents=True)
    (report_only / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a recording"):
        rebuild_recording_html_report(runs_root, "task_session_only")


def test_resolve_deletable_run_folder_accepts_unicode(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "錄製 測試")
    target = resolve_deletable_run_folder(runs_root, "錄製 測試")
    assert target.name == "錄製 測試"


def test_add_recording_event_click_copies_monitor_offset(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_click_offset")
    event_path = run_root / "events" / "event_002.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["monitor_index"] = 1
    event["monitor_offset"] = [1920, 0]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")

    result = add_recording_event(
        runs_root,
        "recording_add_click_offset",
        kind="click",
        instruction="點擊「下一步」",
        after_event_index=2,
    )
    assert result["event_index"] == 3
    added = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert added["kind"] == "click"
    assert added["cursor_xy"] is None
    assert added["monitor_index"] == 1
    assert added["monitor_offset"] == [1920, 0]


def test_rerun_recording_event_yolo_ocr_null_cursor_needs_pick(
    tmp_path: Path, monkeypatch
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_yolo_null_cursor")
    event_path = run_root / "events" / "event_001.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["cursor_xy"] = None
    event["monitor_offset"] = [100, 200]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    original_instruction = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )["instruction"]

    def fake_yolo(event_obj, *, run_dir, persist_debug=True):
        payload = {
            "event_index": event_obj.index,
            "cursor_xy": None,
            "local_cursor": None,
            "candidates": [
                {
                    "bbox": [10, 10, 20, 20],
                    "center": [20, 20],
                    "class_name": "text",
                    "text": "搜尋",
                },
                {
                    "bbox": [40, 40, 30, 14],
                    "center": [55, 47],
                    "class_name": "text",
                    "text": "確定",
                },
            ],
            "candidate_text": "搜尋 / 確定",
            "detection_count": 2,
        }
        (run_dir / "yolo_ocr").mkdir(exist_ok=True)
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "used_vision": True,
            "candidates": payload["candidates"],
            "detection_count": 2,
            "candidate_text": "搜尋 / 確定",
        }

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    result = rerun_recording_event_yolo_ocr(
        runs_root, "recording_yolo_null_cursor", 1
    )
    assert result["needs_pick_target"] is True
    assert result["candidate_count"] == 2
    assert result["instruction"] == original_instruction
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == original_instruction


def test_pick_recording_event_target_sets_cursor_and_rebuilds(
    tmp_path: Path, monkeypatch
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_pick_target")
    event_path = run_root / "events" / "event_001.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["cursor_xy"] = None
    event["monitor_offset"] = [1000, 100]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "cursor_xy": None,
                "local_cursor": None,
                "candidates": [
                    {
                        "bbox": [10, 10, 20, 20],
                        "center": [20, 20],
                        "class_name": "text",
                        "text": "搜尋",
                    },
                    {
                        "bbox": [80, 90, 40, 16],
                        "center": [100, 98],
                        "class_name": "text",
                        "text": "確定",
                    },
                ],
                "detection_count": 2,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def fake_yolo(event_obj, *, run_dir, persist_debug=True):
        assert event_obj.cursor_xy == (1100, 198)
        payload = {
            "event_index": event_obj.index,
            "cursor_xy": list(event_obj.cursor_xy),
            "local_cursor": [100, 98],
            "candidates": [
                {
                    "bbox": [80, 90, 40, 16],
                    "center": [100, 98],
                    "class_name": "text",
                    "text": "確定",
                },
                {
                    "bbox": [10, 10, 20, 20],
                    "center": [20, 20],
                    "class_name": "text",
                    "text": "搜尋",
                },
            ],
            "candidate_text": "[index 0] text=確定\n[index 1] text=搜尋",
            "detection_count": 2,
        }
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "used_vision": True,
            "candidates": payload["candidates"],
            "detection_count": 2,
            "candidate_text": payload["candidate_text"],
            "local_cursor": (100, 98),
        }

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    result = pick_recording_event_target(
        runs_root,
        "recording_pick_target",
        1,
        primary_index=1,
    )
    assert result["cursor_xy"] == [1100, 198]
    assert "確定" in result["instruction"]

    saved = json.loads(event_path.read_text(encoding="utf-8"))
    assert saved["cursor_xy"] == [1100, 198]
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == result["instruction"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "確定" in html
    assert 'class="pick-target"' not in html


def test_runs_report_server_pick_target_endpoint(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_pick")

    monkeypatch.setattr(
        "src.common.runs_report_server.http_handler.pick_recording_event_target",
        lambda *args, **kwargs: {
            "instruction": "將滑鼠移到「確定」文字，並點擊滑鼠一下。",
            "cursor_xy": [50, 60],
            "primary_index": 0,
            "candidate_count": 2,
        },
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps({"primary_index": 1}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_pick/events/1/pick_target",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["cursor_xy"] == [50, 60]
        assert "確定" in payload["instruction"]
    finally:
        server.stop()


def test_replay_overlay_save_persists_instruction_and_verify_checks(tmp_path: Path) -> None:
    from app_main_hub import MainHub
    from src.common.session_html import window_verify_check_rows

    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_overlay_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "disappeared": [
            {"title": "快顯主機", "class_name": "Popup", "process_name": "explorer.exe"},
        ],
        "clipboard": "copied",
    }
    analysis["window_verify_disabled"] = ["clipboard"]
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")
    rows = window_verify_check_rows(analysis)
    assert rows[0][0] == "disappeared"
    assert rows[0][1] == 0
    assert rows[0][2] == "視窗消失"
    assert "快顯主機" in rows[0][3]
    assert "<" not in rows[0][3]
    assert rows[0][4] is True
    assert ("clipboard", None, "剪貼簿", "copied", False) in rows

    hub = MainHub.__new__(MainHub)
    hub._persist_replay_step_edit(
        run_root,
        1,
        instruction="點擊「新目標」",
        disabled=["disappeared:0"],
        skip_on_fail=True,
        continue_only_on_fail=False,
    )

    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"] == "點擊「新目標」"
    assert saved["window_verify_disabled"] == ["disappeared:0"]
    assert saved["skip_on_fail"] is True
    assert saved["continue_only_on_fail"] is False

    hub._persist_replay_step_edit(
        run_root,
        1,
        instruction="點擊「新目標」",
        disabled=["disappeared:0"],
        skip_on_fail=False,
        continue_only_on_fail=True,
    )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["skip_on_fail"] is False
    assert saved["continue_only_on_fail"] is True

    with pytest.raises(ValueError, match="empty"):
        hub._persist_replay_step_edit(
            run_root,
            1,
            instruction="   ",
            disabled=["disappeared:0"],
        )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"] == "點擊「新目標」"

    with pytest.raises(ValueError, match="mutually exclusive"):
        hub._persist_replay_step_edit(
            run_root,
            1,
            instruction="點擊「新目標」",
            disabled=["disappeared:0"],
            skip_on_fail=True,
            continue_only_on_fail=True,
        )


def test_replay_overlay_delete_drops_unstarted_step_and_keeps_finished(
    tmp_path: Path,
) -> None:
    from app_main_hub import MainHub
    from src.common.run_control import (
        peek_pending_step_jump,
        request_step_jump,
        reset_run_control,
        set_step_busy,
        step_is_busy,
    )

    set_step_busy(True)
    assert step_is_busy() is True
    reset_run_control()
    assert step_is_busy() is False

    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_overlay_delete")
    hub = MainHub.__new__(MainHub)
    hub._active_recording_dir = run_root
    hub._replay_step_instructions = ["first", "second"]
    hub._replay_event_indices = [1, 2]
    hub._replay_nav_index = 1
    hub._replay_nav_held = False
    hub._replay_step_errors = {0: "kept"}
    hub._replay_overlay = None
    hub._replay_run_index = 0
    hub._pending_replay_delete = None
    hub._status = type("Status", (), {"configure": lambda *args, **kwargs: None})()

    hub._finish_replay_step_delete(2, 1, keep_in_session=False)

    assert not (run_root / "events" / "event_002.json").is_file()
    assert not (run_root / "analysis" / "event_002.json").is_file()
    assert hub._replay_step_instructions == ["first"]
    assert hub._replay_event_indices == [1]
    assert hub._replay_nav_index == 0
    assert hub._replay_step_errors == {0: "kept"}

    hub._replay_step_instructions = ["first", "second"]
    hub._replay_event_indices = [1, 2]
    hub._replay_run_index = 1
    hub._finish_replay_step_delete(1, 0, keep_in_session=True)

    assert not (run_root / "events" / "event_001.json").is_file()
    assert hub._replay_step_instructions == ["first", "second"]

    request_step_jump(2)
    hub._replay_step_instructions = ["a", "b", "c"]
    hub._replay_event_indices = [1, 2, 3]
    hub._replay_nav_index = 2
    hub._replay_nav_held = True
    hub._replay_step_errors = {}
    hub._drop_replay_step_from_overlay(0)

    assert peek_pending_step_jump() == 1
    assert hub._replay_step_instructions == ["b", "c"]
    assert hub._replay_nav_index == 1
    reset_run_control()
