import csv
import random
import sys
from pathlib import Path

# Make the src/ package importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from plate_hole_fea.config import DATASET, PLATE, STUDY
from plate_hole_fea.geometry import validate_geometry
from plate_hole_fea.representative_cases import save_representative_cases


GEOMETRY_FIELDS = ["case_id", "width", "height", "x", "y", "a", "b", "shape"]


def _random_center(rng):
    low, high = DATASET.center_range
    return rng.uniform(low, high)


def _random_axis(rng):
    low, high = DATASET.semi_axis_range
    return rng.uniform(low, high)


def generate_case(rng, case_id, shape):
    for _ in range(DATASET.max_attempts_per_case):
        x = _random_center(rng)
        y = _random_center(rng)
        a = _random_axis(rng)
        b = a if shape == "circle" else _random_axis(rng)

        case = {
            "case_id": int(case_id),
            "width": PLATE.width,
            "height": PLATE.height,
            "x": x,
            "y": y,
            "a": a,
            "b": b,
            "shape": shape,
        }

        try:
            validate_geometry(case)
            return case
        except ValueError:
            continue

    raise RuntimeError(f"Could not generate a valid geometry for case {case_id}.")


def write_geometry_dataset(cases, path):
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=GEOMETRY_FIELDS)
        writer.writeheader()
        writer.writerows(cases)


def generate_dataset():
    rng = random.Random(DATASET.random_seed)
    cases = []

    for case_id in range(1, DATASET.ellipse_cases + 1):
        cases.append(generate_case(rng, case_id, shape="ellipse"))

    first_circle_id = DATASET.ellipse_cases + 1
    last_circle_id = DATASET.number_of_cases + 1
    for case_id in range(first_circle_id, last_circle_id):
        cases.append(generate_case(rng, case_id, shape="circle"))

    write_geometry_dataset(cases, STUDY.geometry_dataset_path)
    save_representative_cases(cases, STUDY.representative_cases_path)
    return cases


if __name__ == "__main__":
    dataset = generate_dataset()
    print(f"Saved {len(dataset)} cases to {STUDY.geometry_dataset_path}")
    print(f"Saved representative cases to {STUDY.representative_cases_path}")
