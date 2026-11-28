"""Whole-clean-prediction scaling; this is not conditional/unconditional CFG."""

import math
import re
from contextlib import contextmanager


_SUFFIX = re.compile(
    r":\s*([+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan))\s*\Z",
    re.IGNORECASE,
)


def parse_prompt_weight(prompt: str) -> tuple[str, float]:
    match = _SUFFIX.search(prompt)
    if match is None:
        return prompt, 1.0
    weight = float(match.group(1))
    if not math.isfinite(weight):
        raise ValueError("whole-prompt weight must be finite")
    text = prompt[:match.start()].rstrip()
    if not text.strip():
        raise ValueError("prompt is empty after removing its weight")
    return text, weight


@contextmanager
def weight_clean_prediction(scheduler, weight: float):
    if not math.isfinite(weight):
        raise ValueError("whole-prompt weight must be finite")
    if weight == 1.0:
        # Do not wrap step or round-trip through x0 for the baseline.
        yield
        return

    from diffusers import FlowMatchEulerDiscreteScheduler

    if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        raise TypeError("whole-prompt weighting requires FlowMatchEulerDiscreteScheduler")
    original_step = scheduler.step
    previous_override = scheduler.__dict__.get("step")

    def weighted_step(model_output, timestep, sample, *args, **kwargs):
        if kwargs.get("per_token_timesteps") is not None:
            raise ValueError("per-token sigmas are not supported for whole-prompt weighting")
        if scheduler.step_index is None:
            scheduler._init_step_index(timestep)
        # This is the scheduler's actual sigma AFTER dynamic shifting, not the
        # transformer's normalized timestep or an unshifted linspace value.
        sigma = scheduler.sigmas[scheduler.step_index].to(device=sample.device)
        if sigma <= 0:
            raise ValueError("whole-prompt weighting requires a positive current sigma")
        x = sample.float()
        v = model_output.float()
        x0_weighted = weight * (x - sigma * v)
        v_weighted = (x - x0_weighted) / sigma
        return original_step(v_weighted.to(model_output.dtype), timestep, sample, *args, **kwargs)

    scheduler.step = weighted_step
    try:
        yield
    finally:
        if previous_override is None:
            del scheduler.step
        else:
            scheduler.step = previous_override
