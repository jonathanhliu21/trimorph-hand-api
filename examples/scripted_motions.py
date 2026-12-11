"""Scripted demo trajectories: a finger wave and a V sign.

Ported from MIDAS_RL ``scripts/hand_motions.py``, where they were checked in the
MuJoCo model for link clearance, joint limits and speed. Each trajectory is a
(T, 13) array of motor positions in rad (motor ID order, the hand API frame),
sampled at ``rate`` Hz, starting and ending at the software zero.
"""

import numpy as np


JOINT = {
    name: i
    for i, name in enumerate(
        (
            "thumb_dip", "thumb_mcp", "thumb_cmc_side", "thumb_cmc_roll",
            "index_pip", "index_mcp_pitch", "index_mcp_abad",
            "middle_pip", "middle_mcp_pitch", "middle_mcp_abad",
            "ring_pip", "ring_mcp_pitch", "ring_mcp_abad",
        )
    )
}
REST = np.zeros(13)


def pose(base: np.ndarray = REST, **joints: float) -> np.ndarray:
    """base with the named joints set, in rad."""
    q = np.array(base, dtype=float)
    for name, value in joints.items():
        q[JOINT[name]] = value
    return q


def min_jerk(frames: list[tuple[float, np.ndarray]], rate: float) -> np.ndarray:
    """[(seconds, q), ...] -> samples through every q, each segment a minimum-jerk blend."""
    out = [np.asarray(frames[0][1], dtype=float)]
    for duration, q in frames[1:]:
        q0, q1 = out[-1], np.asarray(q, dtype=float)
        n = max(1, round(duration * rate))
        s = np.arange(1, n + 1) / n
        w = 10 * s**3 - 15 * s**4 + 6 * s**5
        out.extend(q0 + w[:, None] * (q1 - q0))
    return np.array(out)


# Wave: every digit curls and opens CYCLES times (raised-cosine bumps), thumb -> index ->
# middle -> ring, each starting WAVE_LAG s after the previous one.
WAVE_PERIOD, WAVE_LAG, CYCLES = 1.6, 0.3, 2
WAVE_CURL = {
    "thumb": pose(thumb_cmc_roll=0.6, thumb_mcp=-0.6, thumb_dip=-0.6),
    **{f: pose(**{f"{f}_mcp_pitch": -1.2, f"{f}_pip": -1.2}) for f in ("index", "middle", "ring")},
}


def wave(rate: float) -> np.ndarray:
    n = round((CYCLES * WAVE_PERIOD + WAVE_LAG * (len(WAVE_CURL) - 1)) * rate) + 1
    t = np.arange(n) / rate
    q = np.tile(REST, (n, 1))
    for k, curl in enumerate(WAVE_CURL.values()):
        s = (t - k * WAVE_LAG) / WAVE_PERIOD
        bump = np.where((s >= 0) & (s <= CYCLES), 0.5 * (1 - np.cos(2 * np.pi * s)), 0.0)
        q += bump[:, None] * (curl - REST)
    return q


# V sign: ring curled (and spread away from the middle finger), thumb folded over it,
# index and middle spread into a V, two scissor snips, then everything in reverse.
RING_CURLED = pose(ring_mcp_pitch=-1.4, ring_pip=-1.3, ring_mcp_abad=0.35)
THUMB_TUCKED = pose(RING_CURLED, thumb_dip=-0.225, thumb_mcp=-1.353, thumb_cmc_side=0.236, thumb_cmc_roll=1.725)
V_OPEN = pose(THUMB_TUCKED, index_mcp_abad=-0.6, middle_mcp_abad=0.12)


def v_sign(rate: float) -> np.ndarray:
    return min_jerk(
        [
            (0, REST), (1.0, RING_CURLED), (1.2, THUMB_TUCKED), (0.7, V_OPEN), (1.2, V_OPEN),
            (0.35, THUMB_TUCKED), (0.35, V_OPEN), (0.35, THUMB_TUCKED), (0.35, V_OPEN), (1.2, V_OPEN),
            (0.6, THUMB_TUCKED), (1.0, RING_CURLED), (1.0, REST),
        ],
        rate,
    )


MOTIONS = {"wave": wave, "v": v_sign}
