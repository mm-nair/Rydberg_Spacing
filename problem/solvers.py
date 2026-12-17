import numpy as np
import scipy as scp

from problem.environment import (
    AgentInterface,
    BEAM_WAIST_UM_MAX,
    BEAM_WAIST_UM_MIN,
    INTERACTION_STRENGTH_C6_MAX,
    INTERACTION_STRENGTH_C6_MIN,
    MAX_MEASURABLE_SHIFT_MHZ,
    MAXIMUM_SPACING_UM,
    MEASUREMENT_BUDGET,
    MINIMUM_SPACING_UM,
    SHIFT_FLOOR_NOISE_MHZ,
    SHIFT_RELATIVE_NOISE_STD,
    SPILL_FLOOR_NOISE,
    SPILL_RELATIVE_NOISE_STD,
    beam_spill,
    blockade_error,
    interaction_shift_mhz,
    optimal_spacing,
    spill_error,
)

PARAMETER_GRID_SIZE = 200
DECISION_GRID_SIZE = 801
VOI_DECISION_GRID_SIZE = 401

TARGET_SHIFT_MHZ = 40.0
TARGET_SPILL = 0.10
NAIVE_PROBE_SPACING_UM = 4.0

C6_GRID = np.geomspace(INTERACTION_STRENGTH_C6_MIN, INTERACTION_STRENGTH_C6_MAX, PARAMETER_GRID_SIZE)
W_GRID = np.linspace(BEAM_WAIST_UM_MIN, BEAM_WAIST_UM_MAX, PARAMETER_GRID_SIZE)
LOG_C6_GRID = np.log(C6_GRID)
LOG_W_GRID = np.log(W_GRID)
DECISION_SPACING_GRID = np.linspace(MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM, DECISION_GRID_SIZE)
VOI_SPACING_GRID = np.linspace(MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM, VOI_DECISION_GRID_SIZE)

BLOCKADE_ERROR_MATRIX = blockade_error(DECISION_SPACING_GRID[:, None], C6_GRID[None, :])
SPILL_ERROR_MATRIX = spill_error(DECISION_SPACING_GRID[:, None], W_GRID[None, :])
VOI_BLOCKADE_MATRIX = blockade_error(VOI_SPACING_GRID[:, None], C6_GRID[None, :])
VOI_SPILL_MATRIX = spill_error(VOI_SPACING_GRID[:, None], W_GRID[None, :])

PROBE_VAR_LOG_C6 = SHIFT_RELATIVE_NOISE_STD ** 2 + (SHIFT_FLOOR_NOISE_MHZ / TARGET_SHIFT_MHZ) ** 2
PROBE_VAR_LOG_W = (
    (SPILL_RELATIVE_NOISE_STD ** 2 + (SPILL_FLOOR_NOISE / TARGET_SPILL) ** 2)
    / ((2.0 * np.log(1.0 / TARGET_SPILL)) ** 2)
)

def _measurement_log_likelihood(measured_value: float, true_mean, relative_noise_std: float, floor_noise_std: float, upper_cap: float):
    exp_half_var = np.exp(0.5 * relative_noise_std ** 2)
    exp_var = np.exp(relative_noise_std ** 2)
    mean = true_mean * exp_half_var
    std = np.sqrt((true_mean ** 2) * exp_var * (exp_var - 1.0) + floor_noise_std ** 2)

    if measured_value <= 0.0:
        return scp.stats.norm.logcdf(0.0, loc=mean, scale=std)
    elif measured_value >= upper_cap:
        return scp.stats.norm.logsf(upper_cap, loc=mean, scale=std)
    else:
        return scp.stats.norm.logpdf(measured_value, loc=mean, scale=std)

def _normalize_log_weights(log_weights: np.ndarray) -> np.ndarray:
    return np.exp(log_weights - scp.special.logsumexp(log_weights))

def _posterior_median(grid: np.ndarray, weights: np.ndarray) -> float:
    cdf = np.cumsum(weights)
    return np.interp(0.5, cdf, grid)

def _shift_target_spacing(estimated_c6: float) -> float:
    target = (estimated_c6 / TARGET_SHIFT_MHZ) ** (1.0 / 6.0)
    return np.clip(target, MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM)

def _spill_target_spacing(estimated_w: float) -> float:
    target = estimated_w * np.sqrt(np.log(1.0 / TARGET_SPILL) / 2.0)
    return np.clip(target, MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM)

def _bayes_risk_spacing(c6_posterior: np.ndarray, w_posterior: np.ndarray) -> float:
    expected_blockade = BLOCKADE_ERROR_MATRIX @ c6_posterior
    expected_spill = SPILL_ERROR_MATRIX @ w_posterior
    expected_gate_error = expected_blockade + expected_spill - expected_blockade * expected_spill

    return DECISION_SPACING_GRID[np.argmin(expected_gate_error)]

def _one_step_value_of_information(c6_posterior: np.ndarray, w_posterior: np.ndarray) -> tuple[float, float]:
    expected_blockade = VOI_BLOCKADE_MATRIX @ c6_posterior
    expected_spill = VOI_SPILL_MATRIX @ w_posterior
    current_risk = np.min(expected_blockade + expected_spill - expected_blockade * expected_spill)

    risk_given_c6 = np.min(
        VOI_BLOCKADE_MATRIX + expected_spill[:, None] - VOI_BLOCKADE_MATRIX * expected_spill[:, None],
        axis=0,
    )
    risk_given_w = np.min(
        expected_blockade[:, None] + VOI_SPILL_MATRIX - expected_blockade[:, None] * VOI_SPILL_MATRIX,
        axis=0,
    )

    evpi_c6 = max(0.0, current_risk - np.dot(c6_posterior, risk_given_c6))
    evpi_w = max(0.0, current_risk - np.dot(w_posterior, risk_given_w))

    var_log_c6 = np.dot(c6_posterior, (LOG_C6_GRID - np.dot(c6_posterior, LOG_C6_GRID)) ** 2)
    var_log_w = np.dot(w_posterior, (LOG_W_GRID - np.dot(w_posterior, LOG_W_GRID)) ** 2)

    gain_c6 = evpi_c6 * (var_log_c6 / (var_log_c6 + PROBE_VAR_LOG_C6))
    gain_w = evpi_w * (var_log_w / (var_log_w + PROBE_VAR_LOG_W))
    return gain_c6, gain_w

def _update_bayes_probe(agent: AgentInterface, kind: str, log_c6: np.ndarray, log_w: np.ndarray, trace: list[dict] | None) -> None:
    c6_posterior = _normalize_log_weights(log_c6)
    w_posterior = _normalize_log_weights(log_w)

    if kind == "shift":
        spacing_um = _shift_target_spacing(_posterior_median(C6_GRID, c6_posterior))
        measured_value = agent.measure_shift(spacing_um)
        log_c6 += _measurement_log_likelihood(
            measured_value,
            interaction_shift_mhz(spacing_um, C6_GRID),
            SHIFT_RELATIVE_NOISE_STD,
            SHIFT_FLOOR_NOISE_MHZ,
            MAX_MEASURABLE_SHIFT_MHZ,
        )
    elif kind == "spill":
        spacing_um = _spill_target_spacing(_posterior_median(W_GRID, w_posterior))
        measured_value = agent.measure_spill(spacing_um)
        log_w += _measurement_log_likelihood(
            measured_value,
            beam_spill(spacing_um, W_GRID),
            SPILL_RELATIVE_NOISE_STD,
            SPILL_FLOOR_NOISE,
            1.0,
        )
    else:
        raise ValueError(f"Unknown probe kind '{kind}'.")

    if trace is not None:
        est_c6 = _posterior_median(C6_GRID, _normalize_log_weights(log_c6))
        est_w = _posterior_median(W_GRID, _normalize_log_weights(log_w))
        trace.append({
            "kind": kind,
            "spacing_um": spacing_um,
            "value": measured_value,
            "est_c6": est_c6,
            "est_w": est_w,
        })

def constant_solver(agent: AgentInterface, spacing_um: float = 5.0) -> float:
    return agent.submit(spacing_um)

def naive_heuristic_solver(agent: AgentInterface) -> float:
    shift_value = agent.measure_shift(NAIVE_PROBE_SPACING_UM)
    spill_value = agent.measure_spill(NAIVE_PROBE_SPACING_UM)

    estimated_c6 = np.clip(shift_value * (NAIVE_PROBE_SPACING_UM ** 6), INTERACTION_STRENGTH_C6_MIN, INTERACTION_STRENGTH_C6_MAX)

    if spill_value <= 0.0:
        estimated_w = BEAM_WAIST_UM_MIN
    elif spill_value >= 1.0:
        estimated_w = BEAM_WAIST_UM_MAX
    else:
        raw_w = NAIVE_PROBE_SPACING_UM * np.sqrt(-2.0 / np.log(spill_value))
        estimated_w = np.clip(raw_w, BEAM_WAIST_UM_MIN, BEAM_WAIST_UM_MAX)

    chosen_spacing_um, _ = optimal_spacing(estimated_c6, estimated_w)
    return agent.submit(chosen_spacing_um)

def fixed_grid_mle_solver(agent: AgentInterface) -> float:
    total_budget = agent.remaining_budget
    shift_budget = total_budget // 2
    spill_budget = total_budget - shift_budget

    shift_spacings = np.linspace(2.8, 7.2, shift_budget) if shift_budget > 0 else []
    spill_spacings = np.linspace(2.2, 5.8, spill_budget) if spill_budget > 0 else []

    log_likelihood_c6 = np.zeros(PARAMETER_GRID_SIZE)
    for spacing_um in shift_spacings:
        measured_value = agent.measure_shift(spacing_um)
        log_likelihood_c6 += _measurement_log_likelihood(
            measured_value,
            interaction_shift_mhz(spacing_um, C6_GRID),
            SHIFT_RELATIVE_NOISE_STD,
            SHIFT_FLOOR_NOISE_MHZ,
            MAX_MEASURABLE_SHIFT_MHZ,
        )

    log_likelihood_w = np.zeros(PARAMETER_GRID_SIZE)
    for spacing_um in spill_spacings:
        measured_value = agent.measure_spill(spacing_um)
        log_likelihood_w += _measurement_log_likelihood(
            measured_value,
            beam_spill(spacing_um, W_GRID),
            SPILL_RELATIVE_NOISE_STD,
            SPILL_FLOOR_NOISE,
            1.0,
        )

    estimated_c6 = C6_GRID[np.argmax(log_likelihood_c6)]
    estimated_w = W_GRID[np.argmax(log_likelihood_w)]
    chosen_spacing_um, _ = optimal_spacing(estimated_c6, estimated_w)

    return agent.submit(chosen_spacing_um)

def _run_fixed_split_bayes(agent: AgentInterface, use_bayes_risk: bool, trace: list[dict] | None = None) -> float:
    log_c6 = np.zeros(PARAMETER_GRID_SIZE)
    log_w = np.zeros(PARAMETER_GRID_SIZE)

    total_budget = agent.remaining_budget
    shift_budget = total_budget // 2
    spill_budget = total_budget - shift_budget

    for _ in range(shift_budget):
        _update_bayes_probe(agent, "shift", log_c6, log_w, trace)
    for _ in range(spill_budget):
        _update_bayes_probe(agent, "spill", log_c6, log_w, trace)

    c6_posterior = _normalize_log_weights(log_c6)
    w_posterior = _normalize_log_weights(log_w)
    est_c6 = _posterior_median(C6_GRID, c6_posterior)
    est_w = _posterior_median(W_GRID, w_posterior)

    if use_bayes_risk:
        chosen_spacing_um = _bayes_risk_spacing(c6_posterior, w_posterior)
    else:
        chosen_spacing_um, _ = optimal_spacing(est_c6, est_w)

    submitted_spacing_um = agent.submit(chosen_spacing_um)
    if trace is not None:
        trace.append({
            "kind": "submit",
            "spacing_um": submitted_spacing_um,
            "value": None,
            "est_c6": est_c6,
            "est_w": est_w,
        })

    return submitted_spacing_um

def adaptive_bayes_plugin_solver(agent: AgentInterface, trace: list[dict] | None = None) -> float:
    return _run_fixed_split_bayes(agent, use_bayes_risk=False, trace=trace)

def adaptive_bayes_risk_solver(agent: AgentInterface, trace: list[dict] | None = None) -> float:
    return _run_fixed_split_bayes(agent, use_bayes_risk=True, trace=trace)

def dynamic_bayes_risk_solver(agent: AgentInterface, trace: list[dict] | None = None) -> float:
    log_c6 = np.zeros(PARAMETER_GRID_SIZE)
    log_w = np.zeros(PARAMETER_GRID_SIZE)

    if agent.remaining_budget > 0:
        _update_bayes_probe(agent, "shift", log_c6, log_w, trace)
    if agent.remaining_budget > 0:
        _update_bayes_probe(agent, "spill", log_c6, log_w, trace)

    while agent.remaining_budget > 0:
        c6_posterior = _normalize_log_weights(log_c6)
        w_posterior = _normalize_log_weights(log_w)
        gain_c6, gain_w = _one_step_value_of_information(c6_posterior, w_posterior)

        next_kind = "shift" if gain_c6 >= gain_w else "spill"
        _update_bayes_probe(agent, next_kind, log_c6, log_w, trace)

    c6_posterior = _normalize_log_weights(log_c6)
    w_posterior = _normalize_log_weights(log_w)
    est_c6 = _posterior_median(C6_GRID, c6_posterior)
    est_w = _posterior_median(W_GRID, w_posterior)
    chosen_spacing_um = _bayes_risk_spacing(c6_posterior, w_posterior)

    submitted_spacing_um = agent.submit(chosen_spacing_um)
    if trace is not None:
        trace.append({
            "kind": "submit",
            "spacing_um": submitted_spacing_um,
            "value": None,
            "est_c6": est_c6,
            "est_w": est_w,
        })

    return submitted_spacing_um

reference_solver = adaptive_bayes_risk_solver

def benchmark_solvers(seeds=range(200), measurement_budget: int = MEASUREMENT_BUDGET) -> dict[str, dict]:
    from problem.environment import RydbergEnvironment

    solvers = {
        "constant_solver": constant_solver,
        "naive_heuristic_solver": naive_heuristic_solver,
        "fixed_grid_mle_solver": fixed_grid_mle_solver,
        "adaptive_bayes_plugin_solver": adaptive_bayes_plugin_solver,
        "adaptive_bayes_risk_solver": adaptive_bayes_risk_solver,
        "dynamic_bayes_risk_solver": dynamic_bayes_risk_solver,
    }

    results: dict[str, dict] = {}
    for solver_name, solver_fn in solvers.items():
        scores = []
        excess_errors = []
        calls_used = []

        for seed in seeds:
            environment = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
            solver_fn(environment.agent)
            evaluation = environment.evaluate()

            scores.append(evaluation["score"])
            excess_errors.append(evaluation["excess_gate_error"])
            calls_used.append(len(environment.agent.history))

        scores_arr = np.array(scores)
        excess_arr = np.array(excess_errors)
        calls_arr = np.array(calls_used)

        results[solver_name] = {
            "mean_score": float(np.mean(scores_arr)),
            "median_score": float(np.median(scores_arr)),
            "p10_score": float(np.percentile(scores_arr, 10)),
            "mean_excess_gate_error": float(np.mean(excess_arr)),
            "mean_calls_used": float(np.mean(calls_arr)),
        }

    return results

if __name__ == "__main__":
    summary = benchmark_solvers()
    header = f"{'Solver':<30} {'Mean':>8} {'Median':>8} {'P10':>8} {'Excess E':>11} {'Calls':>7}"
    print(header)
    print("-" * len(header))
    for solver_name, metrics in summary.items():
        print(
            f"{solver_name:<30} "
            f"{metrics['mean_score']:>8.4f} "
            f"{metrics['median_score']:>8.4f} "
            f"{metrics['p10_score']:>8.4f} "
            f"{metrics['mean_excess_gate_error']:>11.6f} "
            f"{metrics['mean_calls_used']:>7.2f}"
        )