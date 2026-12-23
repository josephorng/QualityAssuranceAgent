"""Line- and color-segmentation slider definitions and saved parameters."""

from __future__ import annotations

from pathlib import Path

from cua_mcp.input_box_rectangles import (
    LineSegmentParams,
)
from src.common.io_utils import read_json, write_json
from src.common.settings import (
    ROOT_DIR,
)


# key, label, from, to, default, display decimals, step
_LINE_PARAM_SLIDERS: tuple[tuple[str, str, float, float, float, int, float], ...] = (
    ("blur_ksize", "Blur ksize", 1, 31, 5, 0, 2),
    ("canny_low", "Canny low", 0, 255, 50, 0, 1),
    ("canny_high", "Canny high", 0, 255, 150, 0, 1),
    ("rho", "Hough rho", 0.5, 10.0, 1.0, 1, 0.5),
    ("theta_deg", "Theta (deg)", 0.1, 10.0, 1.0, 1, 0.1),
    ("threshold", "Threshold", 1, 300, 100, 0, 1),
    ("min_line_length", "minLineLength", 0, 300, 20, 0, 1),
    ("max_line_gap", "maxLineGap", 0, 100, 0, 0, 1),
    ("min_height", "Min height", 1, 100, 10.0, 1, 0.5),
    ("min_overlap_frac", "Min overlap", 0.0, 1.0, 0.95, 2, 0.01),
    ("min_width_over_height", "Min W/H", 0.5, 50.0, 5.0, 1, 0.5),
    ("vertical_merge_gap", "V merge gap", 0, 200, 60.0, 0, 5),
)

_LINE_PARAM_TOOLTIPS: dict[str, str] = {
    "blur_ksize": (
        "高斯模糊核心大小（奇數）。數值越大越能抑制雜訊，"
        "但也可能把輸入框短邊這類細線糊掉。"
    ),
    "canny_low": (
        "Canny 下限滯後閾值。低於此值的弱邊緣會被忽略，"
        "除非與強邊緣相連。"
    ),
    "canny_high": (
        "Canny 上限滯後閾值。高於此值視為強邊緣。"
        "調高可只保留高對比邊界。"
    ),
    "rho": (
        "Hough 距離解析度（像素）。越小線段定位越精準；"
        "越大則較粗略、較快。"
    ),
    "theta_deg": (
        "Hough 角度解析度（度）。越小越能分辨接近水平／"
        "略微傾斜等細微方向差異。"
    ),
    "threshold": (
        "被認定為直線所需的最低票數。調低可找出更多／較弱線段；"
        "調高則只保留較明顯、較長的線。"
    ),
    "min_line_length": (
        "可接受的最短線段長度（像素）。調低較容易抓到輸入框"
        "較短的左右邊；調高可過濾雜訊小段。"
    ),
    "max_line_gap": (
        "合併共線碎段時允許的最大間隙（像素）。"
        "虛線或斷開邊框可調高此值。"
    ),
    "min_height": (
        "相鄰水平線配對時，兩線之間的最小垂直距離（像素）。"
        "低於此值視為同一條線，不會形成矩形。"
    ),
    "min_overlap_frac": (
        "兩條水平線在 X 軸上重疊長度，須各自達線段長度的此比例才配對。"
        "調低可接受較短的重疊；調高要求更完整的對齊。"
    ),
    "min_width_over_height": (
        "配對矩形寬度 ÷ 高度的最低比例。輸入框通常很扁，"
        "預設較高以過濾非輸入框的形狀。"
    ),
    "vertical_merge_gap": (
        "合併垂直線段時允許的最大 Y 間隙（像素）。表格直線常因"
        "水平格線而斷成多段；調高可串接同一欄的碎段。"
    ),
}


_LINE_SEGMENT_PARAMS_PATH = ROOT_DIR / "line_segment_params.json"


def _line_segment_params_path() -> Path:
    return _LINE_SEGMENT_PARAMS_PATH


def _clamp_line_segment_param(key: str, value: float) -> float:
    for slider_key, _label, lo, hi, _default, _decimals, _step in _LINE_PARAM_SLIDERS:
        if slider_key != key:
            continue
        return max(lo, min(hi, float(value)))
    return float(value)


def _load_line_segment_params() -> LineSegmentParams:
    """Load saved slider values, falling back to defaults for missing/invalid fields."""
    defaults = LineSegmentParams()
    raw = read_json(_line_segment_params_path(), default={})
    if not isinstance(raw, dict):
        return defaults

    def _num(key: str, fallback: float) -> float:
        value = raw.get(key, fallback)
        try:
            return _clamp_line_segment_param(key, float(value))
        except (TypeError, ValueError):
            return fallback

    blur = int(round(_num("blur_ksize", defaults.blur_ksize)))
    if blur % 2 == 0:
        blur = max(1, blur - 1)
    return LineSegmentParams(
        blur_ksize=blur,
        canny_low=int(round(_num("canny_low", defaults.canny_low))),
        canny_high=int(round(_num("canny_high", defaults.canny_high))),
        rho=float(_num("rho", defaults.rho)),
        theta_deg=float(_num("theta_deg", defaults.theta_deg)),
        threshold=int(round(_num("threshold", defaults.threshold))),
        min_line_length=int(round(_num("min_line_length", defaults.min_line_length))),
        max_line_gap=int(round(_num("max_line_gap", defaults.max_line_gap))),
        min_width_over_height=float(
            _num("min_width_over_height", defaults.min_width_over_height)
        ),
        min_overlap_frac=float(_num("min_overlap_frac", defaults.min_overlap_frac)),
        min_height=float(_num("min_height", defaults.min_height)),
        vertical_merge_gap=float(
            _num("vertical_merge_gap", defaults.vertical_merge_gap)
        ),
    )


_COLOR_PARAM_SLIDERS: tuple[tuple[str, str, float, float, float, int, float], ...] = (
    ("num_colors", "Segment count", 0, 300, 120, 0, 5),
    ("min_area_frac", "Min area %", 0.05, 20.0, 0.3, 2, 0.05),
    ("blur_ksize", "Blur ksize", 1, 31, 5, 0, 2),
    ("edge_canny_low", "Canny low", 5, 150, 30, 0, 5),
    ("edge_canny_high", "Canny high", 30, 255, 100, 0, 5),
    ("edge_dilate", "Edge dilate", 0, 8, 2, 0, 1),
    ("slic_compactness", "SLIC compact", 1.0, 30.0, 10.0, 0, 1),
    ("split_max_area_frac", "Split above %", 2.0, 40.0, 6.0, 1, 0.5),
    ("merge_color_dist", "Merge dist", 2.0, 40.0, 10.0, 0, 1),
)

_COLOR_PARAM_TOOLTIPS: dict[str, str] = {
    "num_colors": (
        "Superpixel count (0 uses 1). Higher values yield more candidate regions."
    ),
    "min_area_frac": (
        "Minimum region size as a percentage of total image area. Smaller blobs "
        "are discarded so only large color regions remain."
    ),
    "blur_ksize": (
        "Gaussian blur kernel (odd). Smooths fine texture before segmentation so "
        "clustering follows broad color blocks rather than pixel noise."
    ),
    "edge_canny_low": (
        "Spatial split. Canny lower threshold. Lower values detect more subtle "
        "panel borders and input-box lines."
    ),
    "edge_canny_high": (
        "Spatial split. Canny upper threshold. Raise to keep only strong "
        "structural borders."
    ),
    "edge_dilate": (
        "Spatial split. Dilate detected edge pixels so thin lines become solid "
        "walls when splitting oversized regions."
    ),
    "slic_compactness": (
        "Spatial only. Lower values follow color edges more tightly; higher "
        "values produce more grid-like superpixels."
    ),
    "split_max_area_frac": (
        "Regions larger than this percentage of the image are split again using "
        "internal edges, even when they share one flat color."
    ),
    "merge_color_dist": (
        "LAB color distance for merging only adjacent superpixels or regions. "
        "Non-adjacent same-color areas are never merged."
    ),
}


def _save_line_segment_params(params: LineSegmentParams) -> None:
    write_json(
        _line_segment_params_path(),
        {
            "blur_ksize": int(params.blur_ksize),
            "canny_low": int(params.canny_low),
            "canny_high": int(params.canny_high),
            "rho": float(params.rho),
            "theta_deg": float(params.theta_deg),
            "threshold": int(params.threshold),
            "min_line_length": int(params.min_line_length),
            "max_line_gap": int(params.max_line_gap),
            "min_width_over_height": float(params.min_width_over_height),
            "min_overlap_frac": float(params.min_overlap_frac),
            "min_height": float(params.min_height),
            "vertical_merge_gap": float(params.vertical_merge_gap),
        },
    )
