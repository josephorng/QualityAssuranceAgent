"""Shared helpers and fixtures for the uia_probe tests."""

from __future__ import annotations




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
