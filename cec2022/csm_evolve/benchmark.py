from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
from csm_evolve.paths import REFERENCE_DIR

import numpy as np


DIMENSION = 10
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0
CEC2022_D10_MAX_FES = 200000
GLOBAL_OPTIMA = {
    1: 300.0,
    2: 400.0,
    3: 600.0,
    4: 800.0,
    5: 900.0,
    6: 1800.0,
    7: 2000.0,
    8: 2200.0,
    9: 2300.0,
    10: 2400.0,
    11: 2600.0,
    12: 2700.0,
}
FUNCTION_NAMES = {
    1: "Zakharov",
    2: "Rosenbrock",
    3: "Schaffer F7",
    4: "Step Rastrigin",
    5: "Levy",
    6: "Hybrid Function 2",
    7: "Hybrid Function 10",
    8: "Hybrid Function 6",
    9: "Composition Function 1",
    10: "Composition Function 2",
    11: "Composition Function 6",
    12: "Composition Function 7",
}
INPUT_DATA_DIR = REFERENCE_DIR / "input_data"
_MODULE_IDS = itertools.count()


def cec2022_checkpoints(max_evals: int) -> list[int]:
    """CEC2022 logarithmic checkpoints for the configured D=10 suite."""
    if max_evals < 1:
        raise ValueError("max_evals must be positive")
    return sorted({
        max(1, min(int(max_evals), int(max_evals * 10 ** (k / 5 - 3))))
        for k in range(16)
    } | {int(max_evals)})


def cec2022_run_seeds(function_id: int, runs: int) -> list[int]:
    """Return the CEC2022 D=10 seed mapping for function/run identifiers."""
    if function_id not in GLOBAL_OPTIMA or runs < 1:
        raise ValueError("function_id must be in 1..12 and runs must be positive")
    seed_path = INPUT_DATA_DIR / "Rand_Seeds.txt"
    if not seed_path.is_file():
        raise FileNotFoundError(f"CEC2022 seed data is missing: {seed_path}")
    seeds = np.asarray(np.loadtxt(seed_path), dtype=float).reshape(-1)
    if seeds.size != 1000 or not np.all(np.isfinite(seeds)):
        raise ValueError("CEC2022 Rand_Seeds.txt must contain 1000 finite values")
    first_index = ((DIMENSION // 10) * function_id * runs - runs) % 1000
    indexes = [(first_index + run_id) % 1000 for run_id in range(runs)]
    return [int(seeds[index]) for index in indexes]


class CEC2022Objective:
    """CEC2022 D=10 objective using the suite's published Python kernels and data."""

    dimension = DIMENSION
    lower_bound = LOWER_BOUND
    upper_bound = UPPER_BOUND

    def __init__(self, function_id: int, data_dir: str | Path | None = None):
        if function_id not in GLOBAL_OPTIMA:
            raise ValueError(f"CEC2022 function_id must be in 1..12, got {function_id}.")
        self.function_id = int(function_id)
        self.function_name = FUNCTION_NAMES[self.function_id]
        self.global_optimum = GLOBAL_OPTIMA[self.function_id]
        reference_dir = REFERENCE_DIR
        if data_dir is None:
            data_dir = INPUT_DATA_DIR
        data_dir = Path(data_dir)

        module_name = f"_cec2022_reference_{self.function_id}_{next(_MODULE_IDS)}"
        source_path = reference_dir / "CEC2022.py"
        spec = importlib.util.spec_from_file_location(module_name, source_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load CEC2022 reference kernels from {source_path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self._module = module

        matrix = np.loadtxt(data_dir / f"M_{self.function_id}_D10.txt", dtype=float)
        if self.function_id <= 8:
            if matrix.size != DIMENSION * DIMENSION:
                raise ValueError(f"Invalid CEC2022 F{self.function_id} rotation matrix shape.")
            self.rotation = matrix.reshape(DIMENSION, DIMENSION)
        else:
            if matrix.size % DIMENSION:
                raise ValueError(f"Invalid CEC2022 F{self.function_id} composition matrices.")
            self.rotation = matrix.reshape(-1, DIMENSION)

        shift = np.asarray(
            np.loadtxt(data_dir / f"shift_data_{self.function_id}.txt", dtype=float),
            dtype=float,
        )
        if self.function_id <= 8:
            self.shift = shift.reshape(-1)[:DIMENSION]
        else:
            if shift.ndim != 2 or shift.shape[0] < 9 or shift.shape[1] < DIMENSION:
                raise ValueError(f"Invalid CEC2022 F{self.function_id} composition shift data.")
            self.shift = shift[:9, :DIMENSION].reshape(-1)
        if self.shift.size < DIMENSION or not np.all(np.isfinite(self.shift)):
            raise ValueError(f"Invalid CEC2022 F{self.function_id} shift data.")
        if not np.all(np.isfinite(self.rotation)):
            raise ValueError(f"Invalid CEC2022 F{self.function_id} rotation data.")

        module.M = self.rotation
        module.OShift = self.shift
        module.y = np.zeros(DIMENSION, dtype=float)
        module.z = np.zeros(DIMENSION, dtype=float)
        if 6 <= self.function_id <= 8:
            self.shuffle = np.loadtxt(
                data_dir / f"shuffle_data_{self.function_id}_D10.txt", dtype=int
            ).reshape(-1)
            if sorted(self.shuffle.tolist()) != list(range(1, DIMENSION + 1)):
                raise ValueError(f"Invalid CEC2022 F{self.function_id} shuffle data.")
            module.SS = self.shuffle
        else:
            self.shuffle = None

    def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != DIMENSION:
            raise ValueError(f"Expected points with shape (n, {DIMENSION}).")

        result = np.full(values.shape[0], np.inf, dtype=float)
        valid = np.all(np.isfinite(values), axis=1)
        valid &= np.all(values >= LOWER_BOUND, axis=1)
        valid &= np.all(values <= UPPER_BOUND, axis=1)
        if not np.any(valid):
            return result

        valid_points = values[valid]
        if self.function_id == 1:
            shifted = valid_points - self.shift[:DIMENSION]
            rotated = shifted @ self.rotation.T
            linear = 0.5 * np.arange(1, DIMENSION + 1, dtype=float)
            projection = rotated @ linear
            result[valid] = (
                np.einsum("ij,ij->i", rotated, rotated)
                + projection**2
                + projection**4
                + self.global_optimum
            )
            return result

        scores = np.empty(len(valid_points), dtype=float)
        for index, point in enumerate(valid_points):
            self._module.y.fill(0.0)
            self._module.z.fill(0.0)
            scores[index] = self._evaluate_one(point)
        result[valid] = scores
        return result

    def evaluate(self, point: np.ndarray) -> float:
        return float(self.evaluate_batch(np.asarray(point, dtype=float))[0])

    def _evaluate_one(self, point: np.ndarray) -> float:
        module = self._module
        fid = self.function_id
        if fid == 1:
            value = module.zakharov_func(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 2:
            value = module.rosenbrock_func(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 3:
            value = module.schaffer_F7_func(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 4:
            value = module.step_rastrigin_func(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 5:
            value = module.levy_func(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 6:
            value = module.hf02(point, DIMENSION, self.shift, self.rotation, self.shuffle, 1, 1)
        elif fid == 7:
            value = module.hf10(point, DIMENSION, self.shift, self.rotation, self.shuffle, 1, 1)
        elif fid == 8:
            value = module.hf06(point, DIMENSION, self.shift, self.rotation, self.shuffle, 1, 1)
        elif fid == 9:
            value = module.cf01(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 10:
            value = module.cf02(point, DIMENSION, self.shift, self.rotation, 1, 1)
        elif fid == 11:
            value = module.cf06(point, DIMENSION, self.shift, self.rotation, 1, 1)
        else:
            value = module.cf07(point, DIMENSION, self.shift, self.rotation, 1, 1)
        return float(value + self.global_optimum)


class CEC2022F1(CEC2022Objective):
    """Compatibility name for the original F1 pilot tests."""

    def __init__(self, data_dir: str | Path | None = None):
        super().__init__(1, data_dir=data_dir)
