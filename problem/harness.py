import re
import textwrap

import numpy as np

from problem.environment import (
    AgentInterface,
    MAX_MEASURABLE_SHIFT_MHZ,
    MEASUREMENT_BUDGET,
    RydbergEnvironment,
)
from problem.solvers import reference_solver

DEFAULT_MAX_TURNS = 14

SYSTEM_PROMPT = textwrap.dedent(f"""
    You are calibrating the atom spacing r of a neutral-atom Rydberg array to minimize gate error.
    On each turn, briefly state your updated C6 and w estimate in 1-2 short lines, then end EVERY reply with EXACTLY ONE command on the final line:
    SHIFT <r>
    SPILL <r>
    SUBMIT <r>
    Avoid shift saturation (>= {MAX_MEASURABLE_SHIFT_MHZ:g} MHz) and noise floors, adapt probe spacings from prior readings, and SUBMIT <r> once you have enough information or when budget hits 0.
""").strip()

THINK_BLOCK_PATTERN = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
ACTION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(SHIFT|SPILL|SUBMIT)[*`_:\s]+([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf))(?!(?:\.\d|[A-Za-z0-9_]))",
    flags=re.IGNORECASE,
)

def parse_action(reply: str) -> str | None:
    cleaned = THINK_BLOCK_PATTERN.sub("", reply)
    matches = ACTION_PATTERN.findall(cleaned)
    if not matches:
        return None
    command, raw_number = matches[-1]
    return f"{command.upper()} {raw_number}"

def run_episode(agent: AgentInterface, generate_fn, max_turns: int = DEFAULT_MAX_TURNS) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": agent.prompt()},
    ]
    turns = 0
    parse_errors = 0
    env_errors = 0
    actions: list[str] = []

    while not agent.is_done and turns < max_turns:
        reply = generate_fn(messages)
        turns += 1
        messages.append({"role": "assistant", "content": reply})

        action = parse_action(reply)
        if action is None:
            parse_errors += 1
            messages.append({
                "role": "user",
                "content": "ERROR: no valid command found. End your reply with SHIFT <r>, SPILL <r>, or SUBMIT <r>.",
            })
        else:
            actions.append(action)
            observation = agent.step(action)
            if observation.startswith("ERROR:"):
                env_errors += 1
            messages.append({"role": "user", "content": observation})

    return {
        "messages": messages,
        "submitted_spacing_um": agent.submitted_spacing_um,
        "is_done": agent.is_done,
        "turns": turns,
        "calls_used": len(agent.history),
        "parse_errors": parse_errors,
        "env_errors": env_errors,
        "actions": actions,
    }

def _format_assistant_turn(
    entry: dict,
    est_c6: float | None,
    est_w: float | None,
    last_shift: dict | None,
    last_spill: dict | None,
) -> tuple[str, str]:
    kind = entry["kind"]
    spacing_um = entry["spacing_um"]

    if kind == "shift":
        command = f"SHIFT {spacing_um:.3f}"
        if last_shift is None:
            thought = "Probe mid-range shift to locate C6 without saturating."
        elif last_shift["saturated"]:
            thought = f"Prior shift saturated; step outward, est C6={est_c6:.2e}, target ~40 MHz."
        else:
            thought = f"Got {last_shift['value']:.4g} MHz -> est C6={est_c6:.2e}, target ~40 MHz."
    elif kind == "spill":
        command = f"SPILL {spacing_um:.3f}"
        if last_spill is None:
            if est_c6 is not None:
                thought = f"Est C6={est_c6:.2e}. Now probe mid-range spill to locate beam waist w."
            else:
                thought = "Probe mid-range spill to locate beam waist w."
        else:
            thought = f"Got {last_spill['value']:.4g} -> est w={est_w:.2f} um; refine near S~0.10."
    elif kind == "submit":
        command = f"SUBMIT {spacing_um:.3f}"
        final_c6 = entry["est_c6"] if est_c6 is None else est_c6
        final_w = entry["est_w"] if est_w is None else est_w
        thought = f"Final est C6={final_c6:.2e}, w={final_w:.2f} um. Minimizing expected gate error."
    else:
        raise ValueError(f"Unknown trace kind '{kind}'.")

    return f"{thought}\n{command}", command

def generate_sft_trajectory(seed: int, measurement_budget: int = MEASUREMENT_BUDGET, solver_fn=reference_solver) -> dict:
    env_trace = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
    trace: list[dict] = []
    solver_fn(env_trace.agent, trace=trace)

    env_replay = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": env_replay.agent.prompt()},
    ]

    est_c6 = None
    est_w = None
    last_shift = None
    last_spill = None

    for entry in trace:
        reply, command = _format_assistant_turn(entry, est_c6, est_w, last_shift, last_spill)
        messages.append({"role": "assistant", "content": reply})

        observation = env_replay.agent.step(command)
        messages.append({"role": "user", "content": observation})

        if entry["kind"] == "shift":
            last_shift = env_replay.agent.history[-1]
            est_c6 = entry["est_c6"]
        elif entry["kind"] == "spill":
            last_spill = env_replay.agent.history[-1]
            est_w = entry["est_w"]

    return {
        "seed": seed,
        "messages": messages,
        "evaluation": env_replay.evaluate(),
        "calls_used": len(env_replay.agent.history),
    }

def build_sft_dataset(seeds, measurement_budget: int = MEASUREMENT_BUDGET, solver_fn=reference_solver) -> list[dict]:
    return [generate_sft_trajectory(seed, measurement_budget=measurement_budget, solver_fn=solver_fn) for seed in seeds]

def evaluate_agent(seeds, generate_fn, measurement_budget: int = MEASUREMENT_BUDGET, max_turns: int = DEFAULT_MAX_TURNS) -> dict:
    episodes = []
    scores = []
    valid_flags = []
    calls_used = []
    parse_errors = []
    env_errors = []
    valid_excess_errors = []

    for seed in seeds:
        environment = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
        episode = run_episode(environment.agent, generate_fn, max_turns=max_turns)
        evaluation = environment.evaluate()

        scores.append(evaluation["score"])
        valid_flags.append(1.0 if evaluation["valid"] else 0.0)
        calls_used.append(episode["calls_used"])
        parse_errors.append(episode["parse_errors"])
        env_errors.append(episode["env_errors"])
        if evaluation["excess_gate_error"] is not None:
            valid_excess_errors.append(evaluation["excess_gate_error"])

        episodes.append({
            "seed": seed,
            "evaluation": evaluation,
            "turns": episode["turns"],
            "calls_used": episode["calls_used"],
            "parse_errors": episode["parse_errors"],
            "env_errors": episode["env_errors"],
            "actions": episode["actions"],
            "messages": episode["messages"],
        })

    scores_arr = np.array(scores, dtype=float)
    summary = {
        "mean_score": float(np.mean(scores_arr)) if len(scores_arr) else 0.0,
        "median_score": float(np.median(scores_arr)) if len(scores_arr) else 0.0,
        "p10_score": float(np.percentile(scores_arr, 10)) if len(scores_arr) else 0.0,
        "valid_submission_rate": float(np.mean(valid_flags)) if valid_flags else 0.0,
        "mean_calls_used": float(np.mean(calls_used)) if calls_used else 0.0,
        "mean_parse_errors": float(np.mean(parse_errors)) if parse_errors else 0.0,
        "mean_env_errors": float(np.mean(env_errors)) if env_errors else 0.0,
        "mean_excess_gate_error": float(np.mean(valid_excess_errors)) if valid_excess_errors else None,
    }

    return {
        "summary": summary,
        "episodes": episodes,
    }

if __name__ == "__main__":
    trajectory = generate_sft_trajectory(seed=42)
    messages = trajectory["messages"]

    for message in messages:
        print(f"[{message['role'].upper()}]")
        print(message["content"])
        print()

    total_chars = sum(len(message["content"]) for message in messages)
    approx_tokens = total_chars / 4.0
    print(f"Total chars: {total_chars} (~{approx_tokens:.0f} tokens)")
    print(f"Trajectory eval: {trajectory['evaluation']}")

    assistant_replies = [message["content"] for message in messages if message["role"] == "assistant"]
    reply_iter = iter(assistant_replies)

    env_check = RydbergEnvironment(seed=42)
    replay = run_episode(env_check.agent, lambda _: next(reply_iter))
    replay_eval = env_check.evaluate()

    assert replay["parse_errors"] == 0
    assert replay["env_errors"] == 0
    assert replay_eval["score"] > 0.98
    print(f"Replay check passed: score={replay_eval['score']:.5f}, calls={replay['calls_used']}")
