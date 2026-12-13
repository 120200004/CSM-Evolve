from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def parse_tsplib(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    metadata: dict[str, Any] = {}
    coords: list[tuple[float, float]] = []
    in_coords = False
    with Path(path).open("r", encoding="utf-8") as stream:
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            if in_coords:
                if line.upper() == "EOF":
                    break
                fields = line.split()
                coords.append((float(fields[1]), float(fields[2])))
                continue
            if line.upper() == "NODE_COORD_SECTION":
                in_coords = True
                continue
            if ":" in line:
                key, value = line.split(":", 1)
            else:
                fields = line.split(None, 1)
                if len(fields) != 2:
                    continue
                key, value = fields
            metadata[key.strip().upper()] = value.strip()

    edge_type = metadata.get("EDGE_WEIGHT_TYPE", "EUC_2D").upper()
    if edge_type != "EUC_2D":
        raise ValueError(f"Only EUC_2D is implemented, got {edge_type} in {path}")
    dimension = int(metadata.get("DIMENSION", len(coords)))
    if len(coords) != dimension:
        raise ValueError(f"DIMENSION={dimension}, but read {len(coords)} coordinates from {path}")

    xy = np.asarray(coords, dtype=np.float64)
    delta = xy[:, None, :] - xy[None, :, :]
    distances = np.floor(np.sqrt(np.sum(delta * delta, axis=2)) + 0.5).astype(np.int64)
    np.fill_diagonal(distances, 0)
    return distances, metadata


def tour_length(tour: np.ndarray, distances: np.ndarray) -> int:
    tour = np.asarray(tour, dtype=np.int64)
    return int(np.sum(distances[tour, np.roll(tour, -1)]))


def check_tour(tour: np.ndarray, dimension: int) -> None:
    tour = np.asarray(tour)
    if tour.shape != (dimension,) or not np.array_equal(np.sort(tour), np.arange(dimension)):
        raise ValueError("Algorithm returned a non-Hamiltonian tour")


def nearest_neighbor(distances: np.ndarray, start: int = 0) -> np.ndarray:
    n = distances.shape[0]
    tour = np.empty(n, dtype=np.int64)
    seen = np.zeros(n, dtype=np.bool_)
    current = start
    for pos in range(n):
        tour[pos] = current
        seen[current] = True
        if pos + 1 == n:
            break
        candidates = np.flatnonzero(~seen)
        current = int(candidates[np.argmin(distances[current, candidates])])
    return tour
