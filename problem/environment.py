from dataclasses import dataclass
import textwrap

import numpy as np
import scipy as scp

MINIMUM_SPACING_UM = 2.0
MAXIMUM_SPACING_UM = 10.0
MEASUREMENT_BUDGET = 8

RABI_FREQUENCY_MHZ = 2.0
BLOCKADE_ERROR_COEFFICIENT = 1.0
SPILL_ERROR_COEFFICIENT = 1.0

INTERACTION_STRENGTH_C6_MIN = 5e4
INTERACTION_STRENGTH_C6_MAX = 5e6
BEAM_WAIST_UM_MIN = 1.6
BEAM_WAIST_UM_MAX = 4.0

MAX_MEASURABLE_SHIFT_MHZ = 250.0
SHIFT_RELATIVE_NOISE_STD = 0.08
SHIFT_FLOOR_NOISE_MHZ = 0.5
SPILL_RELATIVE_NOISE_STD = 0.08
SPILL_FLOOR_NOISE = 0.002

# V(r) = C6/r^6
def interaction_shift_mhz(spacing_um: float, interaction_strength_c6: float) -> float:
    return interaction_strength_c6 / (spacing_um ** 6)

# s(r) = e^(-2 * r^2 / w^2)
def beam_spill(spacing_um: float, beam_waist_um: float) -> float:
    return np.exp(-2.0 * (spacing_um ** 2) / (beam_waist_um ** 2))

# e_block(r) = a_b * Omega^2 / (a_b * Omega^2 + V(r)^2)
def blockade_error(spacing_um: float, interaction_strength_c6: float) -> float:
    shift_mhz = interaction_shift_mhz(spacing_um, interaction_strength_c6)
    drive_term = BLOCKADE_ERROR_COEFFICIENT * (RABI_FREQUENCY_MHZ ** 2)
    return drive_term / (drive_term + shift_mhz ** 2)

def spill_error(spacing_um: float, beam_waist_um: float) -> float:
    return SPILL_ERROR_COEFFICIENT * beam_spill(spacing_um, beam_waist_um)

# E(r) = 1 - (1 - e_block(r)) * (1 - e_spill(r))
def gate_error(spacing_um: float, interaction_strength_c6: float, beam_waist_um: float) -> float:
    e_block = blockade_error(spacing_um, interaction_strength_c6)
    e_spill = spill_error(spacing_um, beam_waist_um)

    return e_block + e_spill - e_block * e_spill

def optimal_spacing(interaction_strength_c6: float, beam_waist_um: float) -> tuple[float, float]:
    problem = lambda spacing_um: gate_error(spacing_um, interaction_strength_c6, beam_waist_um)
    result = scp.optimize.minimize_scalar(problem, bounds=(MINIMUM_SPACING_UM, MAXIMUM_SPACING_UM), method="bounded", options={"xatol": 1e-12})

    optimal_spacing_um = result.x
    optimal_gate_error = gate_error(optimal_spacing_um, interaction_strength_c6, beam_waist_um)

    return optimal_spacing_um, optimal_gate_error

@dataclass(frozen=True)
class GroundTruth:
    interaction_strength_c6: float
    beam_waist_um: float
    optimal_spacing_um: float
    optimal_gate_error: float

def _spawn_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    
    ground_truth_seq, noise_seq = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(ground_truth_seq), np.random.default_rng(noise_seq)

def _sample_ground_truth_from_rng(ground_truth_rng: np.random.Generator) -> GroundTruth:
    log10_c6 = ground_truth_rng.uniform(
        np.log10(INTERACTION_STRENGTH_C6_MIN),
        np.log10(INTERACTION_STRENGTH_C6_MAX),
    )

    interaction_strength_c6 = float(10.0 ** log10_c6)
    beam_waist_um = float(ground_truth_rng.uniform(BEAM_WAIST_UM_MIN, BEAM_WAIST_UM_MAX))
    optimal_spacing_um, optimal_gate_error = optimal_spacing(interaction_strength_c6, beam_waist_um)

    return GroundTruth(
        interaction_strength_c6=interaction_strength_c6,
        beam_waist_um=beam_waist_um,
        optimal_spacing_um=optimal_spacing_um,
        optimal_gate_error=optimal_gate_error,
    )

def sample_ground_truth(seed: int) -> GroundTruth:
    ground_truth_rng, _ = _spawn_rngs(seed)
    return _sample_ground_truth_from_rng(ground_truth_rng)

def validate_spacing_um(spacing_um: float) -> float:
    if isinstance(spacing_um, bool):
        raise ValueError("spacing_um must be a finite number")
    
    value = float(spacing_um)
    if not np.isfinite(value) or not (MINIMUM_SPACING_UM <= value <= MAXIMUM_SPACING_UM):
        raise ValueError(f"spacing_um={value} must be within [{MINIMUM_SPACING_UM}, {MAXIMUM_SPACING_UM}]")

    return value

def grade(seed: int, spacing_um: float | None) -> dict:
    ground_truth = sample_ground_truth(seed)

    if spacing_um is None:
        return {
            "seed": seed,
            "valid": False,
            "spacing_um": None,
            "gate_error": None,
            "optimal_spacing_um": ground_truth.optimal_spacing_um,
            "optimal_gate_error": ground_truth.optimal_gate_error,
            "excess_gate_error": None,
            "score": 0.0,
        }
    try:
        validated_spacing_um = validate_spacing_um(spacing_um)
    except (TypeError, ValueError):
        return {
            "seed": seed,
            "valid": False,
            "spacing_um": None,
            "gate_error": None,
            "optimal_spacing_um": ground_truth.optimal_spacing_um,
            "optimal_gate_error": ground_truth.optimal_gate_error,
            "excess_gate_error": None,
            "score": 0.0,
        }
    
    error = float(gate_error(validated_spacing_um, ground_truth.interaction_strength_c6, ground_truth.beam_waist_um))
    excess_gate_error = max(0.0, error - ground_truth.optimal_gate_error)
    score = min(1.0, ground_truth.optimal_gate_error / error) if error > 0.0 else 1.0

    return {
        "seed": seed,
        "valid": True,
        "spacing_um": validated_spacing_um,
        "gate_error": error,
        "optimal_spacing_um": ground_truth.optimal_spacing_um,
        "optimal_gate_error": ground_truth.optimal_gate_error,
        "excess_gate_error": excess_gate_error,
        "score": score,
    }

class AgentInterface:
    def __init__(self, measure_shift_fn, measure_spill_fn, submit_fn, state_fn):
        self._measure_shift_fn = measure_shift_fn
        self._measure_spill_fn = measure_spill_fn
        self._submit_fn = submit_fn
        self._state_fn = state_fn

    @property
    def remaining_budget(self) -> int:
        return self._state_fn()["remaining_budget"]

    @property
    def history(self) -> list[dict]:
        return list(self._state_fn()["history"])

    @property
    def submitted_spacing_um(self) -> float | None:
        return self._state_fn()["submitted_spacing_um"]

    @property
    def is_done(self) -> bool:
        return self._state_fn()["is_done"]

    def measure_shift(self, spacing_um: float) -> float:
        return self._measure_shift_fn(spacing_um)

    def measure_spill(self, spacing_um: float) -> float:
        return self._measure_spill_fn(spacing_um)

    def submit(self, spacing_um: float) -> float:
        return self._submit_fn(spacing_um)

    def step(self, action_text: str) -> str:
        tokens = action_text.strip().split()

        if len(tokens) != 2:
            return "ERROR: expected '<COMMAND> <spacing_um>' (SHIFT, SPILL, or SUBMIT)"
        
        command = tokens[0].upper()

        try:
            spacing_um = float(tokens[1])
        except ValueError:
            return f"ERROR: invalid spacing '{tokens[1]}'."

        try:
            if command == "SHIFT":
                value = self.measure_shift(spacing_um)
                if value >= MAX_MEASURABLE_SHIFT_MHZ:
                    return (
                        f"SHIFT {spacing_um:.4f} -> SATURATED (>= {MAX_MEASURABLE_SHIFT_MHZ:g} MHz) "
                        f"(budget left: {self.remaining_budget})"
                    )
                
                return f"SHIFT {spacing_um:.4f} -> {value:.6g} MHz (budget left: {self.remaining_budget})"
            elif command == "SPILL":
                value = self.measure_spill(spacing_um)
                return f"SPILL {spacing_um:.4f} -> {value:.6g} (budget left: {self.remaining_budget})"
            elif command == "SUBMIT":
                submitted = self.submit(spacing_um)
                return f"SUBMITTED {submitted:.4f}"
            
        except (ValueError, RuntimeError) as error:
            return f"ERROR: {error}"
        
        return f"ERROR: unknown command '{command}'."

    def prompt(self) -> str:
        return textwrap.dedent(f"""
            Pick array spacing r in [{MINIMUM_SPACING_UM}, {MAXIMUM_SPACING_UM}] um to minimize gate error.
            V(r) = C6 / r^6 MHz (hidden C6 in [{INTERACTION_STRENGTH_C6_MIN:.0e}, {INTERACTION_STRENGTH_C6_MAX:.0e}]).
            S(r) = exp(-2 * r^2 / w^2) (hidden w in [{BEAM_WAIST_UM_MIN}, {BEAM_WAIST_UM_MAX}] um).
            Omega = {RABI_FREQUENCY_MHZ} MHz.
            e_block(r) = {BLOCKADE_ERROR_COEFFICIENT} * Omega^2 / ({BLOCKADE_ERROR_COEFFICIENT} * Omega^2 + V(r)^2).
            e_spill(r) = {SPILL_ERROR_COEFFICIENT} * S(r).
            E(r) = 1 - (1 - e_block(r)) * (1 - e_spill(r)). You cannot measure E(r) directly.
            Noise: shift has log-normal rel std {SHIFT_RELATIVE_NOISE_STD} + floor std {SHIFT_FLOOR_NOISE_MHZ} MHz, saturating at {MAX_MEASURABLE_SHIFT_MHZ:g} MHz; spill has log-normal rel std {SPILL_RELATIVE_NOISE_STD} + floor std {SPILL_FLOOR_NOISE}.
            Budget remaining: {self.remaining_budget}.
            Commands: SHIFT <r> | SPILL <r> | SUBMIT <r>
        """).strip()

    def __repr__(self) -> str:
        return f"AgentInterface(remaining_budget={self.remaining_budget}, is_done={self.is_done})"

def _build_agent_interface(interaction_strength_c6: float, beam_waist_um: float, noise_rng: np.random.Generator, measurement_budget: int) -> AgentInterface:
    history: list[dict] = []
    submitted_spacing_um: float | None = None

    def check_can_measure() -> None:
        if submitted_spacing_um is not None:
            raise RuntimeError("Episode already finished")
        if len(history) >= measurement_budget:
            raise RuntimeError("Measurement budget exhausted")

    def measure_shift(spacing_um: float) -> float:
        check_can_measure()

        spacing_um = validate_spacing_um(spacing_um)
        true_shift = interaction_shift_mhz(spacing_um, interaction_strength_c6)
        rel_noise = np.exp(noise_rng.normal(0.0, SHIFT_RELATIVE_NOISE_STD))
        floor_noise = noise_rng.normal(0.0, SHIFT_FLOOR_NOISE_MHZ)
        measured_value = float(np.clip(true_shift * rel_noise + floor_noise, 0.0, MAX_MEASURABLE_SHIFT_MHZ))

        history.append({
            "kind": "shift",
            "spacing_um": spacing_um,
            "value": measured_value,
            "saturated": measured_value >= MAX_MEASURABLE_SHIFT_MHZ,
        })

        return measured_value

    def measure_spill(spacing_um: float) -> float:
        check_can_measure()

        spacing_um = validate_spacing_um(spacing_um)
        true_spill = beam_spill(spacing_um, beam_waist_um)
        rel_noise = np.exp(noise_rng.normal(0.0, SPILL_RELATIVE_NOISE_STD))
        floor_noise = noise_rng.normal(0.0, SPILL_FLOOR_NOISE)
        measured_value = float(np.clip(true_spill * rel_noise + floor_noise, 0.0, 1.0))

        history.append({
            "kind": "spill",
            "spacing_um": spacing_um,
            "value": measured_value,
        })

        return measured_value

    def submit(spacing_um: float) -> float:
        nonlocal submitted_spacing_um

        if submitted_spacing_um is not None:
            raise RuntimeError("Episode already finished.")
        
        submitted_spacing_um = validate_spacing_um(spacing_um)
        return submitted_spacing_um

    def public_state() -> dict:
        return {
            "remaining_budget": measurement_budget - len(history),
            "history": [dict(entry) for entry in history],
            "submitted_spacing_um": submitted_spacing_um,
            "is_done": submitted_spacing_um is not None,
        }
    
    return AgentInterface(
        measure_shift_fn=measure_shift,
        measure_spill_fn=measure_spill,
        submit_fn=submit,
        state_fn=public_state,
    )

class RydbergEnvironment:
    def __init__(self, seed: int, measurement_budget: int = MEASUREMENT_BUDGET):
        if measurement_budget < 0:
            raise ValueError("measurement_budget must be non-negative.")
        
        self._seed = seed
        self._measurement_budget = measurement_budget

        ground_truth_rng, noise_rng = _spawn_rngs(seed)
        self._ground_truth = _sample_ground_truth_from_rng(ground_truth_rng)
        
        self.agent = _build_agent_interface(
            interaction_strength_c6=self._ground_truth.interaction_strength_c6,
            beam_waist_um=self._ground_truth.beam_waist_um,
            noise_rng=noise_rng,
            measurement_budget=measurement_budget,
        )

    @property
    def ground_truth(self) -> GroundTruth:
        return self._ground_truth

    def evaluate(self, spacing_um: float | None = None) -> dict:
        chosen = self.agent.submitted_spacing_um if spacing_um is None else spacing_um
        return grade(self._seed, chosen)

    def __repr__(self) -> str:
        used = self._measurement_budget - self.agent.remaining_budget
        return f"RydbergEnvironment(seed={self._seed}, used={used}/{self._measurement_budget}, is_done={self.agent.is_done})"