import csv
import math

from .config import PLATE


REPRESENTATIVE_FIELDS = [
    "representative_label",
    "case_id",
    "width",
    "height",
    "x",
    "y",
    "a",
    "b",
    "shape",
    "axis_ratio",
    "hole_area_fraction",
    "center_distance",
]


def _with_metrics(case):
    row = dict(case)
    row["case_id"] = int(row["case_id"])
    row["width"] = float(row["width"])
    row["height"] = float(row["height"])
    row["x"] = float(row["x"])
    row["y"] = float(row["y"])
    row["a"] = float(row["a"])
    row["b"] = float(row["b"])
    row["axis_ratio"] = row["a"] / row["b"]
    row["hole_area_fraction"] = (
        math.pi * row["a"] * row["b"] / (PLATE.width * PLATE.height)
    )
    row["center_distance"] = math.hypot(
        row["x"] - PLATE.width / 2,
        row["y"] - PLATE.height / 2,
    )
    return row


def _pick_by_score(cases, selected_ids, score, label, largest=False):
    candidates = sorted(cases, key=score, reverse=largest)

    for row in candidates:
        case_id = int(row["case_id"])
        if case_id not in selected_ids:
            selected_ids.add(case_id)
            picked = dict(row)
            picked["representative_label"] = label
            return picked

    raise RuntimeError(f"Could not select a unique case for {label}.")


def _pick_nearest_target(cases, selected_ids, label, target_x, target_y):
    return _pick_by_score(
        cases,
        selected_ids,
        lambda row: math.hypot(row["x"] - target_x, row["y"] - target_y),
        label,
    )


def select_representative_cases(cases):
    rows = [_with_metrics(case) for case in cases]
    selected_ids = set()
    selected = []

    horizontal = [row for row in rows if row["a"] > row["b"]]
    vertical = [row for row in rows if row["a"] < row["b"]]
    circles = [row for row in rows if row["shape"] == "circle"]

    selected.append(
        _pick_by_score(
            horizontal,
            selected_ids,
            lambda row: row["axis_ratio"],
            "a_much_greater_than_b",
            largest=True,
        )
    )
    selected.append(
        _pick_by_score(
            horizontal,
            selected_ids,
            lambda row: abs(row["axis_ratio"] - 2.0),
            "a_greater_than_b",
        )
    )
    selected.append(
        _pick_by_score(
            vertical,
            selected_ids,
            lambda row: 1.0 / row["axis_ratio"],
            "a_much_less_than_b",
            largest=True,
        )
    )
    selected.append(
        _pick_by_score(
            vertical,
            selected_ids,
            lambda row: abs(row["axis_ratio"] - 0.50),
            "a_less_than_b",
        )
    )
    selected.append(
        _pick_by_score(
            circles,
            selected_ids,
            lambda row: abs(row["a"] - 10.0),
            "a_equals_b_circle",
        )
    )
    selected.append(
        _pick_by_score(
            rows,
            selected_ids,
            lambda row: row["hole_area_fraction"],
            "small_hole",
        )
    )
    selected.append(
        _pick_by_score(
            rows,
            selected_ids,
            lambda row: abs(row["hole_area_fraction"] - 0.08),
            "medium_hole",
        )
    )
    selected.append(
        _pick_by_score(
            rows,
            selected_ids,
            lambda row: row["hole_area_fraction"],
            "large_hole",
            largest=True,
        )
    )
    selected.append(
        _pick_by_score(
            rows,
            selected_ids,
            lambda row: row["center_distance"],
            "near_center",
        )
    )
    selected.append(
        _pick_nearest_target(
            rows, selected_ids, "top_right", target_x=40.0, target_y=40.0
        )
    )
    selected.append(
        _pick_nearest_target(
            rows, selected_ids, "top_left", target_x=10.0, target_y=40.0
        )
    )
    selected.append(
        _pick_nearest_target(
            rows, selected_ids, "bottom_right", target_x=40.0, target_y=10.0
        )
    )
    selected.append(
        _pick_nearest_target(
            rows, selected_ids, "bottom_left", target_x=10.0, target_y=10.0
        )
    )

    return [{field: row[field] for field in REPRESENTATIVE_FIELDS} for row in selected]


def save_representative_cases(cases, path):
    representatives = select_representative_cases(cases)
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=REPRESENTATIVE_FIELDS)
        writer.writeheader()
        writer.writerows(representatives)
    return representatives
