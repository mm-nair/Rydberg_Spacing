import re
import textwrap

import numpy as np

from problem.environment import AgentInterface, MAX_MEASURABLE_SHIFT_MHZ, MEASUREMENT_BUDGET, RydbergEnvironment
from problem.solvers import reference_solver

MAX_TURNS = 14

SYSTEM_PROMPT = textwrap.dedent(f"""
    You are calibrating the atom spacing r of a Rydberg atom array to minimize gate error.
    Each turn, state your updated C6 and w estimates in 1-2 short lines.
    End every reply with exactly one command on the final line: SHIFT <r>, SPILL <r>, or SUBMIT <r>.
    Avoid shift saturation (>= {MAX_MEASURABLE_SHIFT_MHZ:g} MHz) and the noise floors, adapt probe spacings from prior readings, and SUBMIT <r> once you have enough information or when the budget hits 0.
""").strip()

NO_COMMAND_FEEDBACK = "ERROR: no valid command found. End your reply with SHIFT <r>, SPILL <r>, or SUBMIT <r>."

THINK_BLOCK_PATTERN = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
ACTION_PATTERN = re.compile(r"\b(SHIFT|SPILL|SUBMIT)\b[\s*`:_]*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?|nan|inf)", re.IGNORECASE)

def parse_action(reply: str) -> str | None:
    visible_reply = THINK_BLOCK_PATTERN.sub("", reply)
    matches = ACTION_PATTERN.findall(visible_reply)
    if not matches:
        return None

    command, spacing_text = matches[-1]
    return f"{command.upper()} {spacing_text}"

def run_episodes(agents: list[AgentInterface], generate_batch_fn, max_turns: int = MAX_TURNS) -> list[dict]:
    episodes = []
    for agent in agents:
        episodes.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": agent.prompt()},
            ],
            "turns": 0,
            "parse_errors": 0,
            "env_errors": 0,
            "actions": [],
        })

    for _ in range(max_turns):
        active = [index for index, agent in enumerate(agents) if not agent.is_done]
        if not active:
            break

        replies = generate_batch_fn([episodes[index]["messages"] for index in active])
        for index, reply in zip(active, replies):
            episode = episodes[index]
            episode["messages"].append({"role": "assistant", "content": reply})
            episode["turns"] += 1

            action = parse_action(reply)
            if action is None:
                episode["parse_errors"] += 1
                episode["messages"].append({"role": "user", "content": NO_COMMAND_FEEDBACK})
                continue

            observation = agents[index].step(action)
            episode["actions"].append(action)
            if observation.startswith("ERROR:"):
                episode["env_errors"] += 1
            episode["messages"].append({"role": "user", "content": observation})

    for agent, episode in zip(agents, episodes):
        episode["submitted_spacing_um"] = agent.submitted_spacing_um
        episode["is_done"] = agent.is_done
        episode["calls_used"] = len(agent.history)

    return episodes

def run_episode(agent: AgentInterface, generate_fn, max_turns: int = MAX_TURNS) -> dict:
    return run_episodes([agent], lambda batch: [generate_fn(messages) for messages in batch], max_turns)[0]

def _sft_reasoning(kind: str, last_values: dict, est_c6: float | None, est_w: float | None) -> str:
    if kind == "shift" and last_values["shift"] is None:
        return "Probe mid-range shift to locate C6 without saturating."
    elif kind == "shift" and last_values["shift"] >= MAX_MEASURABLE_SHIFT_MHZ:
        return f"Prior shift saturated; step outward, est C6={est_c6:.2e}, target ~40 MHz."
    elif kind == "shift":
        return f"Got {last_values['shift']:.4g} MHz -> est C6={est_c6:.2e}, target ~40 MHz."
    elif kind == "spill" and last_values["spill"] is None:
        return f"Est C6={est_c6:.2e}. Now probe mid-range spill to locate beam waist w."
    elif kind == "spill":
        return f"Got {last_values['spill']:.4g} -> est w={est_w:.2f} um; refine near S~0.10."
    elif kind == "submit":
        return f"Final est C6={est_c6:.2e}, w={est_w:.2f} um. Minimizing expected gate error."

    raise ValueError(f"Unknown trace kind '{kind}'.")

def generate_sft_trajectory(seed: int, measurement_budget: int = MEASUREMENT_BUDGET, solver_fn=reference_solver) -> dict:
    trace = []
    trace_environment = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
    solver_fn(trace_environment.agent, trace=trace)

    replay_environment = RydbergEnvironment(seed=seed, measurement_budget=measurement_budget)
    agent = replay_environment.agent
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": agent.prompt()},
    ]

    last_values = {"shift": None, "spill": None}
    est_c6 = None
    est_w = None

    for entry in trace:
        kind = entry["kind"]
        command = f"{kind.upper()} {entry['spacing_um']:.3f}"
        reasoning = _sft_reasoning(kind, last_values, est_c6, est_w)

        messages.append({"role": "assistant", "content": f"{reasoning}\n{command}"})
        messages.append({"role": "user", "content": agent.step(command)})

        if kind != "submit":
            last_values[kind] = agent.history[-1]["value"]
        est_c6 = entry["est_c6"]
        est_w = entry["est_w"]

    return {
        "seed": seed,
        "messages": messages,
        "evaluation": replay_environment.evaluate(),
        "calls_used": len(agent.history),
    }

def build_sft_dataset(seeds, measurement_budget: int = MEASUREMENT_BUDGET) -> list[dict]:
    return [generate_sft_trajectory(seed, measurement_budget) for seed in seeds]

def evaluate_agent(seeds, generate_batch_fn, measurement_budget: int = MEASUREMENT_BUDGET, max_turns: int = MAX_TURNS, batch_size: int = 64) -> dict:
    seeds = list(seeds)
    episodes = []

    for start in range(0, len(seeds), batch_size):
        batch_seeds = seeds[start:start + batch_size]
        environments = [RydbergEnvironment(seed=seed, measurement_budget=measurement_budget) for seed in batch_seeds]
        batch_episodes = run_episodes([environment.agent for environment in environments], generate_batch_fn, max_turns)

        for seed, environment, episode in zip(batch_seeds, environments, batch_episodes):
            episodes.append({"seed": seed, "evaluation": environment.evaluate(), **episode})

    scores = [episode["evaluation"]["score"] for episode in episodes]
    excess_gate_errors = [episode["evaluation"]["excess_gate_error"] for episode in episodes if episode["evaluation"]["valid"]]

    summary = {
        "mean_score": np.mean(scores),
        "median_score": np.median(scores),
        "p10_score": np.percentile(scores, 10),
        "valid_submission_rate": np.mean([episode["evaluation"]["valid"] for episode in episodes]),
        "mean_calls_used": np.mean([episode["calls_used"] for episode in episodes]),
        "mean_parse_errors": np.mean([episode["parse_errors"] for episode in episodes]),
        "mean_env_errors": np.mean([episode["env_errors"] for episode in episodes]),
        "mean_excess_gate_error": np.mean(excess_gate_errors) if excess_gate_errors else None,
    }

    return {"summary": summary, "episodes": episodes}

if __name__ == "__main__":
    trajectory = generate_sft_trajectory(seed=42)
    messages = trajectory["messages"]

    for message in messages:
        print(f"[{message['role'].upper()}]\n{message['content']}\n")

    total_chars = sum(len(message["content"]) for message in messages)
    print(f"Total chars: {total_chars} (~{total_chars / 4:.0f} tokens)")
    print(f"Trajectory evaluation: {trajectory['evaluation']}")

    replies = iter(message["content"] for message in messages if message["role"] == "assistant")
    environment = RydbergEnvironment(seed=42)
    episode = run_episode(environment.agent, lambda _: next(replies))
    evaluation = environment.evaluate()

    assert episode["parse_errors"] == 0
    assert episode["env_errors"] == 0
    assert evaluation["score"] > 0.98
    
    print(f"Replay check passed: score={evaluation['score']:.5f}, calls={episode['calls_used']}")