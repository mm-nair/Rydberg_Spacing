# Rydberg_Spacing
LLM post-training for choosing optimal Rydberg atom spacing in a noisy environment

![Rydberg Blockade](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcS5dX-GAvpNqQc7ctMTT05xNss4VIJmT1PAzWCN4J_2aUjeHd_BKXaKhnj5&s=10)
> [Diagram of a Rydberg blockade](https://www.researchgate.net/publication/373873020_Multi-qubit_gates_for_Rydberg_atoms_and_applications_in_Entanglement_measurements)

## Task Statement

```
Rydberg atom spacing. Two neutral atoms do a gate through the Rydberg blockade. Closer atoms block better (hidden interaction strength), but the control beams spill onto neighbours more (hidden beam width). The agent can measure the interaction shift and the spill at chosen spacings (noisy, under a budget), but not the gate error itself, then picks the spacing for the array. Score by gate error vs the best spacing.

What to build (Python):
- an environment with hidden ground truth drawn from a seed, and an agent interface (tools + budget)
- a deterministic grader (same seed + same answer = same score)
- a reference solver that only uses the agent interface
- a couple of trivial baselines (constant answer, naive heuristic) that should score clearly worse
- tests showing the hidden values never leak to the agent
- what decision the task tests, why the score means something, known weaknesses

Then the fun part: show post-training improvement. Take a small open model (0.5B-1.5B, e.g. Qwen2.5-Instruct; a free Colab GPU is enough), score it on held-out seeds, do a light SFT or RL pass on training seeds, and show the held-out score goes up. If you can't get post-training working, show transfer instead: train/tune on your task and show it helps on a second, related task you also build, without hurting the first. Report the untuned score, the tuned score and the seeds you used; a small honest gain or an honest null result beats a big one you can't explain.
```

## Problem Formulation and Scoring

Two neutral atoms run a CZ-style gate through the Rydberg blockade. The array spacing r (in um, restricted to [2, 10]) controls two competing error sources:

$$V(r) = \frac{C_6}{r^6}, \qquad e_\text{block}(r) = \frac{\Omega^2}{\Omega^2 + V(r)^2}, \qquad e_\text{spill}(r) = S(r) = e^{-2r^2/w^2}$$

$$E(r) = 1 - \big(1 - e_\text{block}(r)\big)\big(1 - e_\text{spill}(r)\big)$$

Moving the atoms closer increases the van der Waals shift steeply, so the blockade improves. But the Gaussian addressing beam (waist w) leaks more light onto the neighbour, so spill gets worse. The optimal spacing r* sits where the two error terms balance, and it varies substantially from seed to seed because C6 is drawn log-uniformly from [5e4, 5e6] and w uniformly from [1.6, 4.0] um, with Omega fixed at 2 MHz.

The agent never sees E(r). It only gets 8 noisy measurements (by default) split however it wants between SHIFT r (which reads V(r)) and SPILL r (which reads S(r)), and then it has to SUBMIT one spacing. So, the task tests experimental design: the agent has to place probes where they are informative, update its beliefs about C6 and w, and turn those beliefs into a spacing that minimizes an error it cannot observe.

The noise model is the main source of difficulty. Both readings have 8% log-normal relative noise plus an additive floor (0.5 MHz for shift, 0.002 for spill), and shift readings saturate at 250 MHz. The saturation cap matters because without it the problem becomes trivial. At r = 2.0 the shift is C6/64, which is at least ~780 MHz for every seed, so an agent could probe there once, recover C6 to within 8% (the floor is negligible at that magnitude), and stop. With the cap, r = 2.0 always reads SATURATED and carries almost no information. The floors penalize the opposite mistake, since probes placed too far out return a shift or spill buried in additive noise. So, the informative region is a band of intermediate spacings whose location depends on the parameters being estimated, and the agent has to find it adaptively.

Grading is a pure function `grade(seed, spacing_um)`. It rebuilds the ground truth from the seed, finds r* and E* = E(r*) with a bounded scalar minimizer, and returns

$$\text{score} = \min\left(1, \frac{E^*}{E(r)}\right)$$

Invalid submissions (no submit, NaN, out of range, bools, strings) score 0. The ratio form keeps scores comparable across seeds. E* ranges over orders of magnitude depending on C6 and w, so an absolute excess error would be dominated by the hard seeds, whereas a ratio is scale-invariant. A score of 0.5 means the submitted gate error is twice the optimum on any seed, and 1.0 means the submission is optimal. Since the grader only depends on (seed, spacing), the same answer on the same seed always gets the same score no matter what the agent measured along the way.


## Environment Design and Leakage Prevention

The repository is organized as follows:

- `problem/environment.py` has the physics, the ground-truth sampler, the grader, and the `AgentInterface` the agent talks to.
- `problem/solvers.py` has the baselines, the four candidate reference solvers, and a benchmark (`python -m problem.solvers`).
- `problem/harness.py` is the LLM side: the system prompt, the action parser, batched episode rollouts, SFT trajectory generation from the reference solver, and `evaluate_agent`.
- `tests/test_all.py` is the pytest suite (40 passing tests).
- `post_training.ipynb` runs the full baseline -> untuned -> SFT -> tuned pipeline.

Several design choices keep the hidden parameters inaccessible and the grade independent of the agent's behavior.

Each seed goes through `np.random.SeedSequence(seed).spawn(2)` to get two independent streams, one for ground truth and one for measurement noise. As a result the hidden C6 and w are fixed by the seed alone, and nothing the agent does (how many probes, in what order, at what spacings) can shift the ground truth that the grader later reconstructs. A dedicated test checks that evaluating after many different measurement histories always matches `grade(seed, r)` directly.

The agent never gets a reference to the environment. `RydbergEnvironment` builds the `AgentInterface` out of closures (measure shift, measure spill, submit, public state) that capture C6 and w as local variables, so the interface object itself has no ground-truth attributes and no pointer back to the environment. History is handed out as copies, so mutating it doesn't touch internal state. Saturated readings come back clipped at 250 MHz, so the true value never leaks through the saturation path either.

The tests cover the main leakage and correctness risks: public surfaces and string reprs never containing hidden values, closure cells not referencing the environment or the optimum, adversarial `step` inputs (garbage commands, NaN, bools, out-of-range spacings) returning errors without leaking or burning budget, solvers only importing the public interface, grader determinism and bounds across the domain, invalid seeds raising, budget exhaustion and post-submit errors, reproducibility across seeds, and that the reference solver clearly beats the baselines. The harness tests check the parser on messy model output (markdown, think blocks, multiple commands), error counting and turn limits in episodes, and that SFT trajectories replay cleanly without leaking ground truth into the conversation.


## Baselines and Reference Solver

All of the solvers only touch the `AgentInterface`. The table below is the output of `python -m problem.solvers` on seeds 0..199 with budget 8:

| Solver | Mean | Median | P10 | Calls |
|---|---|---|---|---|
| `constant_solver` | 0.4675 | 0.4220 | 0.0459 | 0 |
| `naive_heuristic_solver` | 0.7791 | 0.9639 | 0.3204 | 2 |
| `fixed_grid_mle_solver` | 0.9936 | 0.9975 | 0.9815 | 8 |
| `adaptive_bayes_plugin_solver` | 0.9968 | 0.9986 | 0.9922 | 8 |
| `adaptive_bayes_risk_solver` | 0.9975 | 0.9988 | 0.9932 | 8 |
| `dynamic_bayes_risk_solver` | 0.9973 | 0.9988 | 0.9930 | 8 |

The constant solver submits r = 5.0. The naive heuristic does one SHIFT and one SPILL at r = 4.0, inverts both formulas, and submits the optimum for those point estimates. Its median of 0.96 looks reasonable, but its P10 of 0.32 shows how badly it fails in the tail. Whenever C6 is large enough that the shift at r = 4.0 saturates, the inverted C6 is pinned at 250 x 4^6 and badly underestimated, and whenever w is small enough that the spill at r = 4.0 is lost in the floor, it reads ~0 and the heuristic snaps w to its lower bound. In both cases it submits a poor spacing with no indication that anything went wrong, which is the failure mode the saturation cap and the floors were designed to expose.

The four candidates all keep a 200-point grid posterior over C6 (log-spaced) and w, using a likelihood that accounts for the noise floor and treats saturated or zero readings as censored.

- `fixed_grid_mle_solver` probes a fixed set of spacings (4 shifts across 2.8-7.2, 4 spills across 2.2-5.8) and plugs the grid MLE into the optimizer.
- `adaptive_bayes_plugin_solver` spends half the budget on shifts and half on spills, but places each probe adaptively from the current posterior median, aiming for a ~40 MHz shift and a ~0.10 spill (comfortably between the floor and saturation), then plugs the posterior medians into the optimizer.
- `adaptive_bayes_risk_solver` uses the same probing but picks the spacing that minimizes the posterior expected gate error instead of plugging in point estimates.
- `dynamic_bayes_risk_solver` does one of each, then picks shift vs spill each step by a one-step value-of-information estimate.

I went with `adaptive_bayes_risk_solver` as `reference_solver`. It had the best mean and P10, and the dynamic version didn't actually beat it (its VOI rule lands on 3 to 5 shifts for 189 of 200 seeds, so it mostly rediscovers a near-even split). It is also a better teacher for a 1.5B model. It always does 4 shifts, then 4 spills, then submits, and each probe follows a simple "measure, re-estimate, re-aim at the target" rhythm. A small model can plausibly imitate that pattern in text, whereas a VOI-driven ordering that changes per seed is much harder to learn from 300 examples.


## Post-Training Qwen2.5-1.5B-Instruct

The seed splits are pinned in the notebook and saved in the metrics file:

- train: seeds 0..299 (SFT trajectories from the reference solver), budget 8
- ID test: seeds 1000..1049, budget 8
- OOD test: seeds 2000..2024, budget 4

OOD here means same physics, new seeds, and half the measurement budget, which is a shift in the procedure rather than in the physics.

The untuned model gets the environment prompt plus a short system prompt asking it to state its estimates and end each reply with one command. For SFT, each reference trajectory is replayed through a fresh environment and turned into a conversation with short reasoning lines ("Got 45.12 MHz -> est C6=5.59e+05, target ~40 MHz.") followed by the command. 300 trajectories became 2700 training rows. Training was LoRA (r = 16, alpha = 32, all linear layers) for 2 epochs at lr 2e-4, about 38 minutes on the 3060 Ti, with loss going from 0.83 to about 0.14.

Results from `results/metrics_Qwen_Qwen2.5-1.5B-Instruct.json`:

| Agent | ID mean | ID P10 | ID valid | ID calls | OOD mean | OOD P10 | OOD valid | OOD calls |
|---|---|---|---|---|---|---|---|---|
| Constant | 0.490 | 0.079 | 100% | 0 | 0.447 | 0.043 | 100% | 0 |
| Naive | 0.834 | 0.435 | 100% | 2 | 0.804 | 0.463 | 100% | 2 |
| Untuned LLM | 0.035 | 0.002 | 100% | 0 | 0.031 | 0.001 | 100% | 0 |
| Tuned LLM | 0.955 | 0.874 | 100% | 8 | 0.000 | 0.000 | 0% | 4 |
| Reference | 0.998 | 0.995 | 100% | 8 | 0.994 | 0.984 | 100% | 4 |

![Score distributions per agent](results/scores_Qwen_Qwen2.5-1.5B-Instruct.png)

![Gate error U-curve on the ID seed with the largest tuning gain, with every agent's submission and the tuned model's probes](results/ucurve_Qwen_Qwen2.5-1.5B-Instruct.png)

A few engineering choices made this run cleanly on a local RTX 3060 Ti (8 GB) while keeping the notebook Colab-ready and model-agnostic. Initially I built SFT examples as one long conversation with the assistant turns unmasked, but chat templates like Qwen3 and SmolLM3 rewrite earlier turns (stripping think blocks), so the masks stop lining up. So, each assistant turn is its own training row, where the prompt is exactly what the model sees at eval time and only the reply tokens carry loss. Evaluation uses a batched `run_episodes` that steps every episode in lockstep and generates for all active episodes at once, which took a full eval from roughly an hour down to about a minute. And the training batch is 1 with gradient accumulation 8, since batch 4 ran out of memory on the float32 logits over Qwen's ~152k vocab.


## Analysis of Results

In-distribution, the improvement is large. The untuned model replies `SUBMIT 2.0` on every seed without measuring anything. That is a valid submission, so it never errors, but r = 2.0 is spill-dominated for almost every seed, hence the 0.035 mean. After SFT the model scores 0.955 mean / 0.874 P10, submits validly on all 50 seeds with 0 parse or environment errors, uses all 8 calls, and improves on all 50 seeds (mean per-seed gain +0.92).

The tuned model also adapts its probes to the readings it receives. On seed 1001 its first probe `SHIFT 4.808` came back SATURATED, so it wrote "Prior shift saturated; step outward" and probed at 6.786, then settled near 40 MHz and submitted 6.19 against an optimum of 5.96 (score 0.891). On seed 1024 its first spill at 2.998 read 0, so it estimated w near the lower bound and stepped inward to `SPILL 2.000` for the rest of its spill budget, submitting 3.79 against an optimum of 3.71 (score 0.951). These are the same two cases that cause the naive heuristic's worst failures.

The remaining gap to the reference (0.955 vs 0.998) is mainly numerical. The model's C6 and w estimates imitate posterior medians rather than computing real Bayesian updates, so they drift, and the worst ID seed (1033) still lands at 0.760.

The OOD result is a complete failure, and all 25 episodes fail in the same way. It spends all 4 calls on SHIFT (the training data always opens with 4 shifts), and on turn 5 sees `budget left: 0`. Seed 2000's reply is

```
Final est C6=9.90e+04. Now probe mid-range spill to locate beam waist w.
SPILL 2.998
```

The zero-budget cue did trigger the "Final est" phrasing it learned for the submit turn, but the memorized 4-shift/4-spill script still forced a SPILL. The environment answers `ERROR: Measurement budget exhausted`, and from there it keeps asking for more measurements (mostly alternating SHIFT and SPILL) until it hits the 14-turn cap, averaging 10 env errors per episode and never submitting. The parser is not at fault. The model never saw a budget of 4 during training, and none of the SFT traces contain a budget-exhausted error, so it has no learned way to recover from one. An earlier training run with the same setup scored 0.41 OOD (64% valid), so whether the model occasionally reaches a SUBMIT varies between runs, but the underlying problem is the same.

The direct next steps are mixed-budget SFT trajectories (have the reference solver generate episodes at budgets 2 through 8 so submitting at zero budget is learned directly rather than being an artifact of one fixed script), and then online RL, something like GRPO against the deterministic grader, so the model gets rewarded for recovering from errors and budgeting flexibly instead of only copying one solver.


## Limitations

This is a simplified model, and it differs from real neutral-atom hardware in several important ways.

- The pure C6/r^6 van der Waals form is perturbative. At short spacings it breaks down (Forster resonances, state mixing between nearby Rydberg pair states), which is the regime where real tradeoffs are hardest to model.
- It models one isolated atom pair. A real 2D array has next-nearest-neighbour blockade and crosstalk, so the best spacing depends on geometry and not just on a single pair.
- The `AgentInterface` closures cleanly isolate the public interface for well-behaved agents and for the tests, but this is all in one Python process. Adversarial code could still bypass it through Python introspection, so true sandboxing would need a subprocess or RPC boundary.
- SFT is capped by the reference solver's strategy and breaks as soon as the model goes off-policy, as the OOD run shows. Learning recovery and flexible budgeting would need RL or at least much more varied demonstrations.


## Reproduction

For the CPU parts (tests, solver benchmark, harness self-check), `requirements.txt` has everything:

```
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -v
python -m problem.solvers
python -m problem.harness
```

If you use Nix, `nix develop` gives the same CPU environment (and `direnv` picks it up through `.envrc`).

`post_training.ipynb` runs directly on a Colab GPU. It installs its own dependencies there and clones this repo if needed. Swap models by changing `MODEL_ID` in the config cell (Qwen2.5, Qwen3, Llama 3.2, and SmolLM3 presets are listed), and set `ENABLE_THINKING` / `USE_4BIT` for thinking models or tight VRAM. Outputs (metrics JSON, plots, and the LoRA adapter, which is gitignored) go under `results/`.

To run the notebook locally, `flake.nix` has a CUDA training shell:

```
nix develop .#training -c jupyter nbconvert --to notebook --execute post_training.ipynb
```

Currently that shell is pinned to `sm_86` (the RTX 3060 Ti) to keep the CUDA builds small, so change `cudaCapabilities` in `flake.nix` for a different GPU. A full run is about 45 minutes, most of which is training.


## Use of AI Tools

I used AI coding and review tools (Anthropic's Opus & Google's Neon) throughout, mainly for writing up the hefty sections of the code, debugging, and drafting parts of this write-up. All of the physics equations, anti-leakage checks, experiments, and failure analysis were verified directly against the code, the test suite, and the saved metrics.