"""HamilToniQ core: QAOA MaxCut, original mixer families and XY edge scheduling.

The graph definitions, mixer operators, cost sign convention, QAOA layer order,
COBYLA optimizer, and greedy coupling-map grouping follow the supplied
HamilToniQ notebook. This module provides a clean importable interface for the web app.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Statevector

MIXERS = {
    "X Mixer": "x_mixer",
    "XY Ring": "xy_mixer_ring",
    "XY Parity": "xy_mixer_parity",
    "XY Full": "xy_mixer_full",
}
PROBLEMS = ["Standard", "Three-Regular", "SK"]


def QAOA_Graph_Creator(label: str = "Standard") -> nx.Graph:
    """Original HamilToniQ graph instances."""
    graph = nx.Graph()
    if label == "Standard":
        graph.add_nodes_from([0, 1, 2, 3])
        # Preserve the original notebook's fifth vertex, introduced by edges.
        graph.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (4, 1), (4, 2), (4, 3)])
    elif label == "Three-Regular":
        graph.add_nodes_from(range(8))
        graph.add_edges_from([
            (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 6),
            (2, 7), (3, 4), (3, 7), (4, 6), (5, 6), (5, 7),
        ])
    elif label == "SK":
        graph = nx.complete_graph(7)
    else:
        raise ValueError(f"Unknown problem type: {label}")
    return graph


def x_mixer(qc: QuantumCircuit, n: int, beta: float) -> QuantumCircuit:
    for i in range(n):
        qc.rx(2 * beta, i)
    return qc


def xy_mixer_ring(qc: QuantumCircuit, n: int, beta: float) -> QuantumCircuit:
    for i in range(n - 1):
        qc.append(XXPlusYYGate(2 * beta, 0), [i, i + 1])
    if n > 1:
        qc.append(XXPlusYYGate(2 * beta, 0), [0, n - 1])
    return qc


def xy_mixer_full(qc: QuantumCircuit, n: int, beta: float) -> QuantumCircuit:
    for i in range(n):
        for j in range(i + 1, n):
            qc.append(XXPlusYYGate(2 * beta), [i, j])
    return qc


def xy_mixer_parity(qc: QuantumCircuit, n: int, beta: float) -> QuantumCircuit:
    # Keep the two alternating passes from the original notebook.
    for i in range(n - 1)[::2]:
        qc.append(XXPlusYYGate(2 * beta), [i, i + 1])
    for i in range(n - 1)[1::2]:
        qc.append(XXPlusYYGate(2 * beta), [i, i + 1])
    return qc


def get_mixer_from_string(mixer_str: str, qc: QuantumCircuit, nqubits: int, beta: float) -> QuantumCircuit:
    funcs = {
        "x_mixer": x_mixer,
        "xy_mixer_ring": xy_mixer_ring,
        "xy_mixer_parity": xy_mixer_parity,
        "xy_mixer_full": xy_mixer_full,
    }
    if mixer_str not in funcs:
        raise ValueError(f"Unknown mixer: {mixer_str}")
    return funcs[mixer_str](qc, nqubits, beta)


def maxcut_obj(solution: str, graph: nx.Graph) -> float:
    """Original negative-cut objective (minimizing it maximizes the cut)."""
    return -sum(1 for i, j in graph.edges() if solution[i] != solution[j])


def create_qaoa_circ(graph: nx.Graph, mixer_str: str, theta: Iterable[float], no_meas: bool = True) -> QuantumCircuit:
    theta = list(theta)
    if len(theta) == 0 or len(theta) % 2:
        raise ValueError("theta must contain p beta values followed by p gamma values")
    nqubits = graph.number_of_nodes()
    n_layers = len(theta) // 2
    betas, gammas = theta[:n_layers], theta[n_layers:]
    qc = QuantumCircuit(nqubits)
    qc.h(range(nqubits))
    for layer in range(n_layers):
        for u, v in graph.edges():
            qc.rzz(2 * float(gammas[layer]), int(u), int(v))
        get_mixer_from_string(mixer_str, qc, nqubits, float(betas[layer]))
    if not no_meas:
        qc.measure_all()
    return qc


def _probabilities_node_order(statevector: Statevector, n: int) -> dict[str, float]:
    # Qiskit bitstrings are displayed most-significant classical bit first.
    # Reverse to make character i correspond to graph node i, as in the notebook.
    raw = statevector.probabilities_dict()
    return {key[::-1]: float(prob) for key, prob in raw.items()}


def compute_expectation_sv(probabilities: dict[str, float], graph: nx.Graph) -> float:
    return float(sum(maxcut_obj(bits, graph) * prob for bits, prob in probabilities.items()))


def exact_maxcut(graph: nx.Graph) -> tuple[int, list[str]]:
    n = graph.number_of_nodes()
    best = -1
    solutions: list[str] = []
    for value in range(2**n):
        bits = format(value, f"0{n}b")
        cut = -maxcut_obj(bits, graph)
        if cut > best:
            best, solutions = cut, [bits]
        elif cut == best:
            solutions.append(bits)
    return best, solutions


def evaluate_theta(graph: nx.Graph, mixer_str: str, theta: Iterable[float]) -> dict:
    qc = create_qaoa_circ(graph, mixer_str, theta, no_meas=True)
    sv = Statevector.from_instruction(qc)
    probs = _probabilities_node_order(sv, graph.number_of_nodes())
    expected_cut = -compute_expectation_sv(probs, graph)
    optimum, optimum_states = exact_maxcut(graph)
    best_cut = max(-maxcut_obj(bits, graph) for bits in probs)
    p_opt = sum(prob for bits, prob in probs.items() if -maxcut_obj(bits, graph) == optimum)
    ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    return {
        "circuit": qc,
        "probabilities": probs,
        "expected_cut": float(expected_cut),
        "optimum_cut": int(optimum),
        "approximation_ratio": float(expected_cut / optimum) if optimum else 1.0,
        "best_sample_cut": int(best_cut),
        "optimal_probability": float(p_opt),
        "top_states": [(bits, float(prob), -maxcut_obj(bits, graph)) for bits, prob in ranked[:12]],
        "optimal_states": optimum_states,
    }


def optimize_qaoa(graph: nx.Graph, mixer_str: str, p: int = 1, maxiter: int = 100, seed: int = 7) -> dict:
    """COBYLA optimization using exact statevector expectation (no QPU required)."""
    rng = np.random.default_rng(seed)
    initial = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, 2 * np.pi, p)])
    evaluations = 0

    def objective(theta):
        nonlocal evaluations
        evaluations += 1
        return evaluate_theta(graph, mixer_str, theta)["expected_cut"] * -1

    result = minimize(objective, initial, method="COBYLA", options={"maxiter": int(maxiter), "rhobeg": 0.5})
    metrics = evaluate_theta(graph, mixer_str, result.x)
    metrics.update({
        "theta": [float(x) for x in result.x],
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_evaluations": int(evaluations),
        "optimizer_iterations": int(getattr(result, "nit", evaluations)),
        "optimizer_fun": float(result.fun),
    })
    return metrics


def find_sub_group(coupling_map: Iterable[tuple[int, int]], color: bool = False):
    """Original HamilToniQ greedy edge grouping: shared-endpoint edges use different steps."""
    edges = [(min(int(u), int(v)), max(int(u), int(v))) for u, v in coupling_map]
    edges = list(dict.fromkeys(edges))
    if not edges:
        return ([], []) if color else []
    steps = {edge: None for edge in edges}
    sorted_edges = sorted(edges)
    for edge in sorted_edges:
        adjacent_steps = {
            steps[other] for other in sorted_edges
            if other != edge and set(other).intersection(edge) and steps[other] is not None
        }
        step = 0
        while step in adjacent_steps:
            step += 1
        steps[edge] = step
    grouped = [[] for _ in range(max(steps.values()) + 1)]
    for edge, step in steps.items():
        grouped[step].append(edge)
    if not color:
        return grouped
    palette = [[float((i * 0.61803398875) % 1), float((i * 0.38196601125) % 1), 0.65, 1.0] for i in range(len(grouped))]
    edge_colors = [palette[steps[edge]] for edge in edges]
    return grouped, edge_colors


def circuit_metrics(qc: QuantumCircuit) -> dict:
    ops = qc.count_ops()
    two_qubit = sum(count for gate, count in ops.items() if qc.num_qubits > 1 and gate in {"rzz", "xx_plus_yy", "cx", "cz", "swap"})
    return {
        "qubits": int(qc.num_qubits),
        "depth": int(qc.depth() or 0),
        "gate_count": int(qc.size()),
        "two_qubit_gates": int(two_qubit),
        "gate_breakdown": {str(k): int(v) for k, v in ops.items()},
    }
