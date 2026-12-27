from dataclasses import dataclass
from pathlib import Path


# config.py lives at <project_root>/src/plate_hole_fea/config.py, so the
# project root is two levels up.  All generated artifacts are written to the
# top-level results/ folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Unit system: N - mm - MPa  (consistent)                                       #
#   length          : mm      (so a 50 mm plate = 5 cm)                         #
#   force           : N                                                         #
#   stress / modulus: MPa = N/mm^2                                             #
#   => displacements come out in mm, stresses in MPa.                          #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PlateConfig:
    # 50 mm = 5 cm square plate.
    width: float = 50.0
    height: float = 50.0


@dataclass(frozen=True)
class GeometryDatasetConfig:
    ellipse_cases: int = 4000
    circle_cases: int = 4000
    random_seed: int = 20260619

    center_range: tuple = (10.0, 40.0)
    semi_axis_range: tuple = (1.0, 12.5)
    edge_clearance: float = 0.5
    max_attempts_per_case: int = 10000

    @property
    def number_of_cases(self):
        return self.ellipse_cases + self.circle_cases


@dataclass(frozen=True)
class MaterialConfig:
    thickness: float = 1.0          # mm
    youngs_modulus: float = 200e3   # MPa (= 200 GPa), steel, in the N-mm-MPa system
    poisson_ratio: float = 0.3


@dataclass(frozen=True)
class LoadConfig:
    remote_stress: float = 50.0     # MPa remote uniaxial tension on the right edge


@dataclass(frozen=True)
class StudyConfig:
    mesh_sizes: tuple = (
        15.0, 10.0, 7.5, 5.0, 4.0, 3.0, 2.5, 2.0,
        1.5, 1.25, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125,
    )
    displacement_l2_error_limit_percent: float = 2.0
    stress_l2_error_limit_percent: float = 5.0
    hole_edge_divisions: float = 8.0

    geometry_dataset_path: Path = RESULTS_DIR / "geometry_dataset.csv"
    representative_cases_path: Path = RESULTS_DIR / "representative_cases.csv"
    convergence_results_path: Path = RESULTS_DIR / "grid_convergence_results.csv"
    simulation_results_path: Path = RESULTS_DIR / "simulation_results.csv"
    optimal_mesh_path: Path = RESULTS_DIR / "optimal_mesh_size.txt"
    plot_dir: Path = RESULTS_DIR / "plots"


PLATE = PlateConfig()
DATASET = GeometryDatasetConfig()
MATERIAL = MaterialConfig()
LOADS = LoadConfig()
STUDY = StudyConfig()
