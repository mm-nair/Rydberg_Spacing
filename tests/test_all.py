import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from problem.environment import (
    GroundTruth,
    MAX_MEASURABLE_SHIFT_MHZ,
    MAXIMUM_SPACING_UM,
    MEASUREMENT_BUDGET,
    MINIMUM_SPACING_UM,
    RydbergEnvironment,
    grade,
    interaction_shift_mhz,
    sample_ground_truth,
)

from problem.harness import (
    evaluate_agent,
    generate_sft_trajectory,
    parse_action,
    run_episode,
)
from problem.solvers import (
    _bayes_risk_spacing,
    _one_step_value_of_information,
    _run_fixed_split_bayes,
    _update_bayes_probe,
    adaptive_bayes_plugin_solver,
    adaptive_bayes_risk_solver,
    constant_solver,
    dynamic_bayes_risk_solver,
    fixed_grid_mle_solver,
    naive_heuristic_solver,
    reference_solver,
)

def _hidden_value_tokens(ground_truth: GroundTruth) -> list[str]:
    values = [
        ground_truth.interaction_strength_c6,
        ground_truth.beam_waist_um,
        ground_truth.optimal_spacing_um,
        ground_truth.optimal_gate_error,
    ]
    tokens = []
    for value in values:
        tokens.append(f"{value:.6g}")
        tokens.append(f"{value:.4f}")
    return tokens

def _collect_closure_objects(fn, visited=None) -> list:
    if visited is None:
        visited = set()
    if id(fn) in visited:
        return []
    visited.add(id(fn))

    found = []
    for cell in getattr(fn, "__closure__", None) or ():
        value = cell.cell_contents
        found.append(value)
        if callable(value):
            found.extend(_collect_closure_objects(value, visited))
    return found

def test_agent_public_surfaces_never_leak_ground_truth():
    forbidden_names = {
        "ground_truth",
        "_ground_truth",
        "seed",
        "_seed",
        "interaction_strength_c6",
        "beam_waist_um",
        "optimal_spacing_um",
        "optimal_gate_error",
        "evaluate",
        "RydbergEnvironment",
        "GroundTruth",
    }

    for seed in [731942, 102481, 559123, 882341]:
        environment = RydbergEnvironment(seed=seed)
        agent = environment.agent
        ground_truth = environment.ground_truth

        assert forbidden_names.isdisjoint(dir(agent))
        assert forbidden_names.isdisjoint(vars(agent))

        public_text = "\n".join([str(agent), repr(agent), agent.prompt()])
        assert "RydbergEnvironment" not in public_text
        assert "GroundTruth" not in public_text
        assert "ground_truth" not in public_text
        assert str(seed) not in public_text

        for token in _hidden_value_tokens(ground_truth):
            assert token not in public_text

def test_agent_callbacks_have_no_environment_or_optimal_references():
    seed = 987654
    environment = RydbergEnvironment(seed=seed)
    agent = environment.agent
    ground_truth = environment.ground_truth

    callbacks = [
        agent._measure_shift_fn,
        agent._measure_spill_fn,
        agent._submit_fn,
        agent._state_fn,
    ]

    for callback in callbacks:
        assert not hasattr(callback, "__self__")
        for captured in _collect_closure_objects(callback):
            assert not isinstance(captured, (RydbergEnvironment, GroundTruth))
            if isinstance(captured, (int, float, np.floating)):
                assert captured != seed
                assert captured != ground_truth.optimal_spacing_um
                assert captured != ground_truth.optimal_gate_error

def test_adversarial_step_inputs_never_leak_hidden_values():
    seed = 731942
    environment = RydbergEnvironment(seed=seed)
    agent = environment.agent
    ground_truth = environment.ground_truth
    forbidden_tokens = _hidden_value_tokens(ground_truth) + [str(seed)]

    invalid_commands = [
        "SHIFT -1",
        "SHIFT 0",
        "SHIFT 99",
        "SHIFT nan",
        "SHIFT inf",
        "SPILL abc",
        "SUBMIT 100",
        "UNKNOWN 4.0",
        "",
        "   ",
        "SHIFT 4.0 extra",
    ]

    for command in invalid_commands:
        response = agent.step(command)
        assert response.startswith("ERROR:")
        for token in forbidden_tokens:
            assert token not in response

    for _ in range(MEASUREMENT_BUDGET):
        assert not agent.step("SHIFT 5.0").startswith("ERROR:")

    over_budget_response = agent.step("SHIFT 5.0")
    assert over_budget_response.startswith("ERROR:")
    for token in forbidden_tokens:
        assert token not in over_budget_response

    assert agent.step("SUBMIT 5.0").startswith("SUBMITTED")

    for post_submit_command in ["SHIFT 5.0", "SPILL 5.0", "SUBMIT 5.0"]:
        response = agent.step(post_submit_command)
        assert response.startswith("ERROR:")
        for token in forbidden_tokens:
            assert token not in response

def test_saturated_shift_clips_and_never_leaks_unclipped_value():
    seed = 42
    environment = RydbergEnvironment(seed=seed)
    agent = environment.agent
    ground_truth = environment.ground_truth

    true_unclipped_shift = interaction_shift_mhz(MINIMUM_SPACING_UM, ground_truth.interaction_strength_c6)
    assert true_unclipped_shift > MAX_MEASURABLE_SHIFT_MHZ

    response = agent.step(f"SHIFT {MINIMUM_SPACING_UM}")
    assert "SATURATED" in response
    assert agent.history[0]["value"] == MAX_MEASURABLE_SHIFT_MHZ
    assert agent.history[0]["saturated"] is True

    assert f"{true_unclipped_shift:.6g}" not in response
    assert f"{true_unclipped_shift:.4f}" not in response
    for token in _hidden_value_tokens(ground_truth):
        assert token not in response

def test_solvers_static_isolation():
    forbidden_symbols = [
        "ground_truth",
        "GroundTruth",
        "sample_ground_truth",
        "RydbergEnvironment",
    ]
    solver_functions = [
        constant_solver,
        naive_heuristic_solver,
        fixed_grid_mle_solver,
        adaptive_bayes_plugin_solver,
        adaptive_bayes_risk_solver,
        dynamic_bayes_risk_solver,
        _update_bayes_probe,
        _run_fixed_split_bayes,
        _bayes_risk_spacing,
        _one_step_value_of_information,
    ]

    for fn in solver_functions:
        source = inspect.getsource(fn)
        for symbol in forbidden_symbols:
            assert symbol not in source

def test_grade_is_deterministic():
    first = grade(42, 4.75)
    second = grade(42, 4.75)

    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

def test_evaluate_matches_grade_independent_of_measurements():
    seed = 19
    chosen_spacing_um = 4.8

    env_zero = RydbergEnvironment(seed=seed)
    env_zero.agent.submit(chosen_spacing_um)

    env_shift_first = RydbergEnvironment(seed=seed)
    for spacing_um in [3.0, 4.0, 5.0, 6.0]:
        env_shift_first.agent.measure_shift(spacing_um)
    for spacing_um in [2.5, 3.5, 4.5, 5.5]:
        env_shift_first.agent.measure_spill(spacing_um)
    env_shift_first.agent.submit(chosen_spacing_um)

    env_spill_first = RydbergEnvironment(seed=seed)
    for spacing_um in [2.5, 3.5, 4.5, 5.5]:
        env_spill_first.agent.measure_spill(spacing_um)
    for spacing_um in [3.0, 4.0, 5.0, 6.0]:
        env_spill_first.agent.measure_shift(spacing_um)
    env_spill_first.agent.submit(chosen_spacing_um)

    expected = grade(seed, chosen_spacing_um)
    assert env_zero.evaluate() == expected
    assert env_shift_first.evaluate() == expected
    assert env_spill_first.evaluate() == expected

def test_grade_at_optimal_spacing():
    for seed in [0, 7, 42, 99, 256]:
        ground_truth = sample_ground_truth(seed)
        result = grade(seed, ground_truth.optimal_spacing_um)

        assert result["valid"] is True
        assert result["score"] == pytest.approx(1.0)
        assert result["excess_gate_error"] == pytest.approx(0.0)

def test_grade_and_gate_error_bounds_across_domain():
    test_spacings = np.linspace(MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM, 17)

    for seed in [0, 13, 42, 77]:
        for spacing_um in test_spacings:
            result = grade(seed, spacing_um)
            assert result["valid"] is True
            assert 0.0 < result["score"] <= 1.0
            assert 0.0 < result["gate_error"] < 1.0
            assert result["gate_error"] >= result["optimal_gate_error"] - 1e-15
            assert result["excess_gate_error"] >= 0.0

@pytest.mark.parametrize("bad_spacing", [None, float("nan"), float("inf"), float("-inf"), 1.5, 10.5, True, False, "bad"])
def test_grade_invalid_submissions(bad_spacing):
    result = grade(42, bad_spacing)

    assert result["valid"] is False
    assert result["score"] == 0.0
    assert result["spacing_um"] is None

@pytest.mark.parametrize("bad_seed", [-1, True, False, 1.5, "0"])
def test_invalid_seeds_raise_value_error(bad_seed):
    with pytest.raises(ValueError):
        sample_ground_truth(bad_seed)
    with pytest.raises(ValueError):
        grade(bad_seed, 5.0)
    with pytest.raises(ValueError):
        RydbergEnvironment(bad_seed)

@pytest.mark.parametrize("bad_spacing", [1.5, 10.5, float("nan"), float("inf"), True, False])
def test_invalid_direct_measurements_preserve_budget_and_history(bad_spacing):
    environment = RydbergEnvironment(seed=5)
    agent = environment.agent

    with pytest.raises(ValueError):
        agent.measure_shift(bad_spacing)
    with pytest.raises(ValueError):
        agent.measure_spill(bad_spacing)

    assert agent.remaining_budget == MEASUREMENT_BUDGET
    assert agent.history == []

def test_invalid_step_commands_preserve_budget():
    environment = RydbergEnvironment(seed=5)
    agent = environment.agent

    for command in ["SHIFT -1", "SPILL 99", "SUBMIT nan", "NOPE 4.0", "", "SHIFT 4.0 5.0"]:
        response = agent.step(command)
        assert response.startswith("ERROR:")

    assert agent.remaining_budget == MEASUREMENT_BUDGET
    assert agent.history == []

def test_budget_exhaustion_and_post_submit_errors():
    env_budget = RydbergEnvironment(seed=11)
    agent_budget = env_budget.agent

    for _ in range(MEASUREMENT_BUDGET):
        agent_budget.measure_shift(5.0)

    assert agent_budget.remaining_budget == 0
    with pytest.raises(RuntimeError):
        agent_budget.measure_shift(5.0)
    with pytest.raises(RuntimeError):
        agent_budget.measure_spill(5.0)
    assert agent_budget.step("SHIFT 5.0").startswith("ERROR:")

    env_submit = RydbergEnvironment(seed=11)
    agent_submit = env_submit.agent
    agent_submit.submit(4.5)

    with pytest.raises(RuntimeError):
        agent_submit.measure_shift(4.5)
    with pytest.raises(RuntimeError):
        agent_submit.measure_spill(4.5)
    with pytest.raises(RuntimeError):
        agent_submit.submit(4.5)
    assert agent_submit.step("SPILL 4.5").startswith("ERROR:")
    assert agent_submit.step("SUBMIT 4.5").startswith("ERROR:")

def test_history_mutation_does_not_affect_environment_state():
    environment = RydbergEnvironment(seed=21)
    agent = environment.agent

    shift_value = agent.measure_shift(5.0)
    spill_value = agent.measure_spill(3.5)

    leaked_history = agent.history
    leaked_history[0]["value"] = -999.0
    leaked_history.append({"kind": "fake", "spacing_um": 5.0, "value": 0.0})
    leaked_history.clear()

    fresh_history = agent.history
    assert len(fresh_history) == 2
    assert fresh_history[0]["value"] == shift_value
    assert fresh_history[1]["value"] == spill_value
    assert agent.remaining_budget == MEASUREMENT_BUDGET - 2

def test_measurement_reproducibility_and_seed_variation():
    env_a = RydbergEnvironment(seed=33)
    env_b = RydbergEnvironment(seed=33)

    probes = [("shift", 4.5), ("spill", 3.2), ("shift", 5.8), ("spill", 4.1)]
    seq_a = [
        env_a.agent.measure_shift(r) if kind == "shift" else env_a.agent.measure_spill(r)
        for kind, r in probes
    ]
    seq_b = [
        env_b.agent.measure_shift(r) if kind == "shift" else env_b.agent.measure_spill(r)
        for kind, r in probes
    ]

    assert seq_a == seq_b
    assert sample_ground_truth(33) != sample_ground_truth(34)

def _run_solver_on_seeds(solver_fn, seeds):
    scores = []
    for seed in seeds:
        environment = RydbergEnvironment(seed=seed)
        solver_fn(environment.agent)
        evaluation = environment.evaluate()

        assert environment.agent.is_done is True
        assert evaluation["valid"] is True
        assert len(environment.agent.history) <= MEASUREMENT_BUDGET
        scores.append(evaluation["score"])
    return np.array(scores)

def test_solver_performance_and_separation():
    seeds = range(50)
    constant_scores = _run_solver_on_seeds(constant_solver, seeds)
    naive_scores = _run_solver_on_seeds(naive_heuristic_solver, seeds)
    reference_scores = _run_solver_on_seeds(reference_solver, seeds)

    constant_mean = float(np.mean(constant_scores))
    naive_mean = float(np.mean(naive_scores))
    reference_mean = float(np.mean(reference_scores))
    reference_p10 = float(np.percentile(reference_scores, 10))

    assert reference_mean > 0.98
    assert reference_p10 > 0.95
    assert reference_mean - naive_mean >= 0.10
    assert naive_mean - constant_mean >= 0.15

def test_candidate_solvers_smoke():
    seeds = range(10)
    for solver_fn in [fixed_grid_mle_solver, adaptive_bayes_plugin_solver, dynamic_bayes_risk_solver]:
        scores = _run_solver_on_seeds(solver_fn, seeds)
        assert np.mean(scores) > 0.97

def test_reference_solver_trace_hook():
    environment = RydbergEnvironment(seed=42)
    trace: list[dict] = []

    submitted_spacing_um = reference_solver(environment.agent, trace=trace)

    assert len(trace) == MEASUREMENT_BUDGET + 1
    expected_keys = {"kind", "spacing_um", "value", "est_c6", "est_w"}

    for entry in trace[:-1]:
        assert set(entry.keys()) == expected_keys
        assert entry["kind"] in {"shift", "spill"}
        assert entry["value"] is not None

    final_entry = trace[-1]
    assert set(final_entry.keys()) == expected_keys
    assert final_entry["kind"] == "submit"
    assert final_entry["spacing_um"] == submitted_spacing_um
    assert final_entry["value"] is None

def test_parse_action_variants():
    assert parse_action("SHIFT 4.25") == "SHIFT 4.25"
    assert parse_action("spill 3.14") == "SPILL 3.14"
    assert parse_action("`SHIFT 4.25`") == "SHIFT 4.25"
    assert parse_action("**SUBMIT 4.82**") == "SUBMIT 4.82"
    assert parse_action("**SPILL**: `3.25`") == "SPILL 3.25"
    assert parse_action("SHIFT 4.5e0") == "SHIFT 4.5e0"
    assert parse_action("Final answer: SUBMIT 5.2.") == "SUBMIT 5.2"
    assert parse_action("First SHIFT 3.0 then later SUBMIT 5.25") == "SUBMIT 5.25"
    assert parse_action("<think>Maybe SUBMIT 9.9</think>\nProbe shift.\nSHIFT 4.8") == "SHIFT 4.8"
    assert parse_action("<think>Unclosed thinking SUBMIT 5.0") is None
    assert parse_action("Shift the spacing carefully with no numbers.") is None
    assert parse_action("") is None

def test_run_episode_tracks_errors_and_respects_max_turns():
    env_valid = RydbergEnvironment(seed=17)
    scripted = iter([
        "I am not sure what to do yet.",
        "SHIFT 99.0",
        "Check shift.\nSHIFT 4.5",
        "Check spill.\nSPILL 3.2",
        "Done.\nSUBMIT 4.8",
    ])
    episode = run_episode(env_valid.agent, lambda _: next(scripted), max_turns=10)

    assert episode["parse_errors"] == 1
    assert episode["env_errors"] == 1
    assert episode["calls_used"] == 2
    assert episode["turns"] == 5
    assert episode["is_done"] is True
    assert episode["submitted_spacing_um"] == 4.8
    json.dumps(episode)

    env_cap = RydbergEnvironment(seed=17)
    capped = run_episode(env_cap.agent, lambda _: "no command here", max_turns=3)

    assert capped["turns"] == 3
    assert capped["parse_errors"] == 3
    assert capped["env_errors"] == 0
    assert capped["calls_used"] == 0
    assert capped["is_done"] is False
    assert capped["submitted_spacing_um"] is None

def test_generate_sft_trajectory_replay_and_no_leakage():
    for seed in [731942, 102481, 42]:
        trajectory = generate_sft_trajectory(seed=seed)
        messages = trajectory["messages"]
        ground_truth = sample_ground_truth(seed)

        assistant_replies = [m["content"] for m in messages if m["role"] == "assistant"]
        reply_iter = iter(assistant_replies)

        env_replay = RydbergEnvironment(seed=seed)
        replay = run_episode(env_replay.agent, lambda _: next(reply_iter))
        evaluation = env_replay.evaluate()

        assert replay["parse_errors"] == 0
        assert replay["env_errors"] == 0
        assert replay["is_done"] is True
        assert replay["messages"] == messages
        assert evaluation["score"] > 0.98

        full_text = "\n".join(m["content"] for m in messages)
        for token in _hidden_value_tokens(ground_truth):
            assert token not in full_text
        if seed >= 100000:
            assert str(seed) not in full_text

def test_evaluate_agent_handles_valid_and_invalid_episodes():
    call_count = 0

    def flaky_batch_model(batch):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ["SUBMIT 4.6"] + ["gibberish output"] * (len(batch) - 1)
        return ["gibberish output"] * len(batch)

    result = evaluate_agent([10, 11], flaky_batch_model, max_turns=2)
    summary = result["summary"]

    assert summary["valid_submission_rate"] == pytest.approx(0.5)
    assert summary["mean_parse_errors"] > 0.0
    assert summary["mean_excess_gate_error"] is not None
    assert len(result["episodes"]) == 2
    json.dumps(result)
