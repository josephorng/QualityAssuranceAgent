"""Color-region spatial ranking of YOLO detections."""

from __future__ import annotations

from dataclasses import dataclass
from PIL import Image

from cua_mcp.color_spatial_segment import (
    ColorRegion,
    ColorSegmentResult,
    SegmentDetection,
    load_color_segment_params,
    region_id_for_box,
    segment_image_by_color,
    spatial_region_rank_for_detections,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_NAMES,
)
from src.ocr_viewer.lines import (
    OcrLine,
    _class_id_for_line,
    _agent_format_detection_rows,
    _is_scrollbar_original_line,
    _is_input_original_line,
)


_SPATIAL_RANK_UNASSIGNED = 10_000


@dataclass(frozen=True)
class YoloSpatialSegmentState:
    result: ColorSegmentResult | None
    spatial_ranks: dict[tuple[int, int, int, int], int]


def _ocr_line_to_segment_detection(line: OcrLine) -> SegmentDetection:
    class_id = _class_id_for_line(line)
    name = (line.class_name or "").strip()
    if not name:
        name = YOLO_CLASS_NAMES.get(class_id, "")
    return SegmentDetection(
        box=tuple(int(v) for v in line.box),
        class_id=class_id,
        class_name=name,
        text=(line.text or "").strip(),
    )


def _lines_for_spatial_segmentation(lines: list[OcrLine]) -> list[OcrLine]:
    return [
        line
        for line in lines
        if not _is_scrollbar_original_line(line) and not _is_input_original_line(line)
    ]


def _format_color_region_row(region: ColorRegion) -> str:
    x0, y0, x1, y1 = region.bbox
    r, g, b = region.mean_color
    return (
        f"#{region.region_id + 1} ({x0},{y0})-({x1},{y1}) "
        f"area={region.area}px rgb=({r},{g},{b})"
    )


def _format_spatial_rank_label(rank: int) -> str:
    if rank == _SPATIAL_RANK_UNASSIGNED:
        return "unassigned"
    return str(rank)


def _build_yolo_spatial_segment_state(
    image: Image.Image | None,
    lines: list[OcrLine],
) -> YoloSpatialSegmentState:
    if image is None:
        return YoloSpatialSegmentState(None, {})
    try:
        params = load_color_segment_params()
        seg_lines = _lines_for_spatial_segmentation(lines)
        seg_dets = [_ocr_line_to_segment_detection(line) for line in seg_lines]
        result = segment_image_by_color(image, params=params, detections=seg_dets)
        spatial_ranks: dict[tuple[int, int, int, int], int] = {}
        if seg_lines:
            landmark_box = tuple(int(v) for v in seg_lines[0].box)
            bx, by, bw, bh = landmark_box
            spatial_ranks = spatial_region_rank_for_detections(
                landmark_box,
                result,
                seg_dets,
                cursor_xy=(bx + bw // 2, by + bh // 2),
            )
        return YoloSpatialSegmentState(result, spatial_ranks)
    except Exception:
        return YoloSpatialSegmentState(None, {})


def _yolo_detection_list_rows(
    lines: list[OcrLine],
    *,
    segment_result: ColorSegmentResult | None = None,
    spatial_ranks: dict[tuple[int, int, int, int], int] | None = None,
) -> list[str]:
    base_rows = _agent_format_detection_rows(lines)
    if segment_result is None:
        return base_rows
    rows: list[str] = []
    for line, base in zip(lines, base_rows):
        box = tuple(int(v) for v in line.box)
        rid = region_id_for_box(
            segment_result.label_map,
            box,
            regions=segment_result.regions,
        )
        region_label = f"#{rid + 1}" if rid is not None else "unassigned"
        rank_label = "—"
        if spatial_ranks is not None:
            rank_label = _format_spatial_rank_label(
                spatial_ranks.get(box, _SPATIAL_RANK_UNASSIGNED)
            )
        index_close = base.find("]")
        if index_close > 0 and base.startswith("[index "):
            row = (
                f"{base[:index_close]}, region {region_label}, rank={rank_label}"
                f"{base[index_close:]}"
            )
        else:
            row = f"{base} region {region_label} rank={rank_label}"
        rows.append(row)
    return rows
