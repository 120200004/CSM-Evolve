from __future__ import annotations

import ast
from typing import Any


# Match the supplied reference evaluator's checks against bypassing evaluation.
# These are not a Python style or numerical-library whitelist.
BLOCKED_MODULES = {
    "builtins", "ftplib", "glob", "http", "importlib", "marshal", "os",
    "pathlib", "pickle", "requests", "shutil", "socket", "subprocess", "sys", "urllib",
}
BLOCKED_CALLS = {"__import__", "eval", "exec", "input", "open"}


def validate_candidate_source(source: str) -> tuple[bool, str]:
    if not isinstance(source, str) or not source.strip():
        return False, "empty source"
    try:
        tree = ast.parse(source)
        compile(tree, "<candidate>", "exec")
    except (SyntaxError, ValueError) as exc:
        return False, f"invalid Python syntax: {exc}"
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    entrypoints = [node for node in functions if node.name == "suggest"]
    if len(entrypoints) != 1:
        return False, "source must define exactly one suggest entrypoint"
    function = entrypoints[0]
    if (function.args.posonlyargs or function.args.kwonlyargs or function.args.vararg
        or function.args.kwarg or len(function.args.args) != 3) or [arg.arg for arg in function.args.args] != [
        "problem", "observations", "seed"
    ]:
        return False, "suggest signature must be suggest(problem, observations, seed)"
    if not any(isinstance(node, ast.Return) for node in ast.walk(function)):
        return False, "suggest is missing a return statement"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in BLOCKED_MODULES:
                    return False, f"unsafe module import is not allowed: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".", 1)[0] in BLOCKED_MODULES:
                return False, f"unsafe module import is not allowed: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            return False, f"blocked call: {node.func.id}"
    return True, ""


# Physical relationships below define distance features, not assumed objective effects.
# Their usefulness is determined only by the task's shared screening trials.
TASK_FEATURES = {
    "agnp_reaction_rate": (
        "silver/reductant and seed/silver ratios, stabilizer and citrate flow",
        """a = float(point["input_AgNO3_flow_uL_min"])
        acid = float(point["input_ascorbic_acid_flow_uL_min"])
        seed_flow = float(point["input_seed_flow_uL_min"])
        row.extend([a / max(acid, 0.6) / 40.0, seed_flow / max(a, 0.6) / 40.0,
                    float(point["input_PVA_flow_uL_min"]) / max(a, 0.6) / 40.0])""",
    ),
    "opv_degradation": (
        "categorical material identity, four-part mixture and donor/acceptor balance",
        """donor = float(point["input_P3HT_weight_fraction"])
        acceptor = float(point["input_PCBM_weight_fraction"]) + float(point["input_oIDTBR_weight_fraction"])
        row.extend([donor * acceptor, float(point["input_component_2_weight_fraction"]) * acceptor])""",
    ),
    "mobile_hydrogen": (
        "quantized dose, total liquid budget, dye and surfactant composition",
        """liquid = [float(point[name]) for name in inputs if name != "P10-MIX1_to_dispense"]
        dyes = ["AcidRed871_0gL_to_dispense", "RhodamineB1_0gL_to_dispense",
                "MethyleneB_250mgL_to_dispense"]
        row.extend([sum(liquid) / 5.0, sum(float(point[name]) for name in dyes) / 5.0,
                    float(point["P10-MIX1_to_dispense"]) * (5.0 - sum(liquid)) / 5.0])""",
    ),
    "n_benzylation_impurity": (
        "temperature, reagent ratios and flow-related residence proxy",
        """flow = float(point["input_amine_flow_rate_ml_min"])
        bromide = float(point["input_benzyl_bromide_to_amine_ratio"])
        solvent = float(point["input_solvent_to_amine_ratio"])
        row.extend([bromide / max(solvent, 0.01), 1.0 / max(flow, 0.01),
                    float(point["input_reactor_temperature_C"]) * bromide / 1000.0])""",
    ),
    "p3ht_cnt_conductivity": (
        "fixed-sum polymer/CNT mixture, total CNT loading and tube-type balance",
        """cnt = [float(point[name]) for name in inputs if name != "input_P3HT_content_percent"]
        total = sum(cnt)
        row.extend([total / 100.0, cnt[0] / max(total, 0.01),
                    (cnt[2] + cnt[3]) / max(total, 0.01)])""",
    ),
}

POLICY_NAMES = (
    "feature_space_filling", "maximin_novelty", "nearest_incumbent",
    "elite_region", "inverse_distance_mean", "inverse_distance_ucb",
    "gaussian_process_ei", "gaussian_process_ucb", "linear_ridge",
    "quadratic_ridge", "adaptive_trust_region", "gaussian_process_pi",
    "rank_neighbor", "balanced_objectives", "stochastic_model",
)

SOURCE_TEMPLATE = '''import math
import numpy as np

def suggest(problem, observations, seed):
    mode = MODE_VALUE
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    pool = problem["candidate_pool"]
    inputs = problem["search_space"]["inputs"]
    objectives = problem["objectives"]
    def encode(point):
        row = []
        for name, spec in inputs.items():
            if spec["type"] == "categorical":
                levels = spec["allowed_values"]
                row.extend([float(point[name] == level) for level in levels])
            else:
                lower, upper = float(spec["lower"]), float(spec["upper"])
                row.append((float(point[name]) - lower) / max(upper - lower, 1e-12))
        FEATURE_LINES
        return row
    C = np.asarray([encode(point) for point in pool], dtype=float)
    if not observations:
        return dict(pool[int(rng.integers(len(pool)))])
    X = np.asarray([encode(item["x"]) for item in observations], dtype=float)
    Y = np.asarray([[float(item["y"][obj["name"]]) *
                     (1.0 if obj["direction"] == "maximize" else -1.0)
                     for obj in objectives] for item in observations], dtype=float)
    lower = np.min(Y, axis=0)
    scale = np.maximum(np.max(Y, axis=0) - lower, 1e-12)
    U = (Y - lower) / scale
    utility = np.mean(U, axis=1)
    D = np.sqrt(np.maximum(0.0, np.sum((C[:, None, :] - X[None, :, :]) ** 2, axis=2)))
    novelty = np.min(D, axis=1)
    best = int(np.argmax(utility))
    if mode == 0:
        score = np.min(np.sqrt(np.maximum(0.0, np.sum(
            (C[:, None, :] - C[None, :, :]) ** 2, axis=2) + np.eye(len(C)) * 1e6)), axis=1)
    elif mode == 1:
        score = novelty
    elif mode == 2:
        score = -D[:, best]
    elif mode == 3:
        elite = np.argsort(utility)[-min(3, len(utility)):]
        score = -np.mean(D[:, elite], axis=1)
    elif mode in (4, 5, 12, 13):
        weights = 1.0 / np.maximum(D, 0.03) ** 2
        values = utility if mode != 12 else np.argsort(np.argsort(utility)).astype(float) / max(1, len(utility) - 1)
        estimate = (weights @ values) / np.maximum(np.sum(weights, axis=1), 1e-12)
        score = estimate + (0.3 * novelty if mode in (5, 13) else 0.0)
        if mode == 13:
            score = score - 0.15 * D[:, best]
    elif mode in (6, 7, 11):
        dimension = max(1, X.shape[1])
        length = max(0.15, 0.5 * dimension ** 0.5)
        XX = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
        K = np.exp(-0.5 * XX / (length * length)) + 1e-5 * np.eye(len(X))
        cross = np.exp(-0.5 * (D / length) ** 2)
        center = float(np.mean(utility))
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, utility - center))
        estimate = center + cross @ alpha
        solved = np.linalg.solve(L, cross.T)
        sigma = np.sqrt(np.maximum(1e-12, 1.0 - np.sum(solved * solved, axis=0)))
        improvement = estimate - float(np.max(utility)) - 0.01
        z = improvement / sigma
        cdf = np.asarray([0.5 * (1.0 + math.erf(float(v) / 2.0 ** 0.5)) for v in z])
        if mode == 6:
            score = improvement * cdf + sigma * np.exp(-0.5 * z * z) / (2.0 * math.pi) ** 0.5
        elif mode == 7:
            score = estimate + 1.5 * sigma
        else:
            score = cdf
    elif mode in (8, 9):
        A = np.column_stack((np.ones(len(X)), X))
        B = np.column_stack((np.ones(len(C)), C))
        if mode == 9:
            A = np.column_stack((A, X * X))
            B = np.column_stack((B, C * C))
        reg = 0.1 * np.eye(A.shape[1])
        coefficient = np.linalg.solve(A.T @ A + reg, A.T @ utility)
        score = B @ coefficient + 0.15 * novelty
    elif mode == 10:
        improvement = float(np.max(utility[-min(15, len(utility)):]) -
                            np.max(utility[:-min(15, len(utility))])) if len(utility) > 15 else 0.0
        radius = 0.45 if improvement > 0.03 else 0.9
        score = -np.abs(D[:, best] - radius) + 0.15 * novelty
    else:
        weights = 1.0 / np.maximum(D, 0.05) ** 2
        estimate = (weights @ utility) / np.maximum(np.sum(weights, axis=1), 1e-12)
        score = estimate + rng.normal(0.0, 0.2, size=len(pool)) * (novelty + 0.05)
    return dict(pool[int(np.argmax(score))])
'''


class _SelectPolicy(ast.NodeTransformer):
    """Specialize the internal template; no model code is evaluated here."""

    def __init__(self, mode: int):
        self.mode = mode

    def visit_Name(self, node: ast.Name):
        if node.id == "mode" and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.Constant(self.mode), node)
        return node

    def visit_If(self, node: ast.If):
        node = self.generic_visit(node)
        test = node.test
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.left, ast.Constant):
            right = test.comparators[0]
            if isinstance(test.ops[0], ast.Eq) and isinstance(right, ast.Constant):
                return node.body if test.left.value == right.value else node.orelse
            if isinstance(test.ops[0], ast.In) and isinstance(right, ast.Tuple):
                if all(isinstance(item, ast.Constant) for item in right.elts):
                    return node.body if test.left.value in [item.value for item in right.elts] else node.orelse
        return node

    def visit_Assign(self, node: ast.Assign):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "mode":
            return None
        return self.generic_visit(node)


POLICY_MECHANISMS = (
    "Isolated-point selection in the feasible feature-space pool",
    "Maximum distance from all observed experiments",
    "Nearest feasible point to the direction-aware incumbent",
    "Refinement around the best three observed experiments",
    "Inverse-distance response interpolation",
    "Inverse-distance response interpolation with novelty bonus",
    "Gaussian-process posterior with expected improvement",
    "Gaussian-process posterior with upper confidence bound",
    "Regularized linear response surface with novelty bonus",
    "Regularized diagonal-quadratic response surface with novelty bonus",
    "Recent-improvement-dependent search radius around the incumbent",
    "Gaussian-process posterior with probability of improvement",
    "Rank-based neighbor interpolation",
    "Response/novelty balance with incumbent proximity",
    "Stochastic response/novelty selection with seeded perturbations",
)


def initial_pool(task_id: str) -> list[dict[str, Any]]:
    from .strong_initialization import TASK_POLICIES, initial_pool as strong_pool
    if task_id in TASK_POLICIES:
        return strong_pool(task_id)
    if task_id not in TASK_FEATURES:
        raise ValueError(f"No task-specific initial algorithms are defined for {task_id}.")
    focus, feature_lines = TASK_FEATURES[task_id]
    result = []
    for mode, (name, mechanism) in enumerate(zip(POLICY_NAMES, POLICY_MECHANISMS, strict=True)):
        source = SOURCE_TEMPLATE.replace("MODE_VALUE", str(mode)).replace("FEATURE_LINES", feature_lines)
        tree = _SelectPolicy(mode).visit(ast.parse(source))
        source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        result.append({
            "name": name,
            "source": source,
            "profile": {
                "algorithm_type": name.replace("_", " "),
                "core_idea": f"{mechanism}; task representation: {focus}.",
                "mechanisms": [focus, mechanism, "Feasible pool selection; observed-data-only fitting"],
                "risks": ["Competitive performance is unverified until screening; representation and model assumptions can fail."],
                "combination_potential": ["Combine this measured mechanism with complementary library mechanisms when supported by screening."],
            },
        })
    return result
