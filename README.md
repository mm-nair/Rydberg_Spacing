# Rydberg_Spacing
LLM post-training for choosing optimal Rydberg atom spacing in a noisy environment

## Problem

Rydberg atom spacing. Two neutral atoms do a gate through the Rydberg blockade. Closer atoms block better (hidden interaction strength), but the control beams spill onto neighbours more (hidden beam width). The agent can measure the interaction shift and the spill at chosen spacings (noisy, under a budget), but not the gate error itself, then picks the spacing for the array. Score by gate error vs the best spacing.

What to build (Python):
- an environment with hidden ground truth drawn from a seed, and an agent interface (tools + budget)
- a deterministic grader (same seed + same answer = same score)
- a reference solver that only uses the agent interface
- a couple of trivial baselines (constant answer, naive heuristic) that should score clearly worse
- tests showing the hidden values never leak to the agent
- what decision the task tests, why the score means something, known weaknesses

Then the fun part: show post-training improvement. Take a small open model (0.5B-1.5B, e.g. Qwen2.5-Instruct; a free Colab GPU is enough), score it on held-out seeds, do a light SFT or RL pass on training seeds, and show the held-out score goes up. If you can't get post-training working, show transfer instead: train/tune on your task and show it helps on a second, related task you also build, without hurting the first. Report the untuned score, the tuned score and the seeds you used; a small honest gain or an honest null result beats a big one you can't explain.