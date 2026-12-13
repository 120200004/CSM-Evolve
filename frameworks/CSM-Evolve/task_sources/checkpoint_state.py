"""Complete-generation checkpoints shared by the CSM task instances."""

from dataclasses import asdict
from pathlib import Path
import os
import pickle
import random
import shutil

import numpy as np


def _copy_path(path):
    absolute = str(Path(path).absolute())
    return "\\\\?\\" + absolute if os.name == "nt" else absolute


def save(solver, generation):
    checkpoint = Path(solver.save_dir) / f"checkpoint_{generation:03d}"
    if checkpoint.exists():
        if (checkpoint / "state.pkl").is_file():
            raise ValueError(f"Checkpoint already exists: {checkpoint}")
        shutil.rmtree(checkpoint)
    checkpoint.mkdir()
    shutil.copytree(_copy_path(solver.algorithm_library.library_path),
                    _copy_path(checkpoint / "algorithm_library"))
    state = {
        "generation": generation,
        "current_code": solver.current_code,
        "generation_stats": [asdict(item) for item in solver.generation_stats],
        "best_codes_history": solver.best_codes_history,
        "best_positions_history": getattr(solver, "best_positions_history", None),
        "best_points_history": getattr(solver, "best_points_history", None),
        "best_sequences_history": getattr(solver, "best_sequences_history", None),
        "program_db_state": {
            name: getattr(solver.program_db, name)
            for name in (
                "programs", "_program_hashes", "mutation_history", "best_features",
                "islands", "island_diversity", "island_performance",
                "generations_since_improvement", "map_elites", "current_generation",
            )
        },
        "performance_records": solver.library_manager.performance_records,
        "consecutive_no_improvement": solver._consecutive_no_improvement,
        "random_state": (random.getstate(), np.random.get_state()),
    }
    pending = checkpoint / "state.pkl.tmp"
    pending.write_bytes(pickle.dumps(state))
    pending.replace(checkpoint / "state.pkl")


def load(solver, stats_type):
    checkpoints = sorted(Path(solver.save_dir).glob("checkpoint_*/state.pkl"))
    if not checkpoints:
        return None
    state = pickle.loads(checkpoints[-1].read_bytes())
    generation = int(state["generation"])
    if checkpoints[-1].parent.name != f"checkpoint_{generation:03d}":
        raise ValueError("Checkpoint generation does not match its directory")
    solver.current_code = state["current_code"]
    solver.generation_stats = [stats_type(**item) for item in state["generation_stats"]]
    solver.best_codes_history = state["best_codes_history"]
    for name in ("best_positions_history", "best_points_history", "best_sequences_history"):
        if state[name] is not None:
            setattr(solver, name, state[name])
    solver._consecutive_no_improvement = state["consecutive_no_improvement"]
    solver.library_manager.performance_records = state["performance_records"]
    random.setstate(state["random_state"][0])
    np.random.set_state(state["random_state"][1])
    for name, value in state["program_db_state"].items():
        setattr(solver.program_db, name, value)
    solver._current_generation = generation
    return generation
