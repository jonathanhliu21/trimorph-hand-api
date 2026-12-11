"""Finger-touch sequence example.

Moves each finger to the Kapandji target position while placing the thumb at
the corresponding recorded touch waypoint. The touches go back and forth
(pointer, middle, ring, middle, pointer, middle, ...) until Ctrl+C, or for
--cycles round trips.

Usage::

    python examples/finger_touch.py
    python examples/finger_touch.py --cycles 3
    python examples/finger_touch.py --once          # single pass, then zero
    python examples/finger_touch.py --hand-port /dev/ttyUSB0

For live tactile visualization, run
``python -m midas_hand_api.tactile.paxini_tactile_qt`` in a separate terminal.
"""

import argparse
import time

import numpy as np

from midas_hand_api import DEFAULT_CONFIG_PATH, HandConfig, MidasHand


THUMB_IDS = (0, 1, 2, 3)
FINGER_IDS = {
    "pointer": (4, 5, 6),
    "middle": (7, 8, 9),
    "ring": (10, 11, 12),
}

FINGER_TARGET_RAD = np.array([-0.51388356, -0.95322344, 0.0])

# Recorded thumb positions for each finger touch.
THUMB_TOUCH = {
    "pointer": np.array([-0.2408, -0.948, 0.1902, 0.8314]),
    "middle":  np.array([0.1273, -0.9434, 0.5016, 1.5585]),
    "ring":    np.array([0.3068, -0.7102, 0.6688, 2.0264]),
}

SEQUENCE = ["pointer", "middle", "ring"]


def load_config(hand_port: str | None) -> HandConfig:
    cfg = HandConfig.load(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else HandConfig()
    if hand_port:
        from dataclasses import replace
        cfg = replace(cfg, port=hand_port)
    return cfg


def set_targets(
    target: np.ndarray,
    hand: MidasHand,
    motor_ids: tuple[int, ...],
    values: np.ndarray,
) -> None:
    for mid, val in zip(motor_ids, values):
        target[hand.motor_ids.index(mid)] = val


def move_and_wait(hand: MidasHand, target: np.ndarray, label: str, hold_s: float = 0.0) -> None:
    print(f"  -> {label}")
    hand.set_positions(target, clip=True)
    deadline = time.monotonic() + 6.0
    reached = False

    while time.monotonic() < deadline:
        pos, vel, _cur = hand.read_pos_vel_cur()
        position_reached = np.all(np.abs(target - pos) <= 0.2)
        velocity_settled = np.all(np.abs(vel) <= 0.1)
        if position_reached and velocity_settled:
            reached = True
            break
        time.sleep(0.02)

    if not reached:
        print("    Warning: target not reached within 6 s.")
    if hold_s > 0:
        time.sleep(hold_s)


def touch(hand: MidasHand, target: np.ndarray, finger_name: str, prev_finger: str | None) -> None:
    """Straighten prev_finger and touch the thumb to finger_name (updates target in place)."""
    if prev_finger is not None:
        set_targets(target, hand, FINGER_IDS[prev_finger], np.zeros(3))
    set_targets(target, hand, THUMB_IDS, THUMB_TOUCH[finger_name])
    set_targets(target, hand, FINGER_IDS[finger_name], FINGER_TARGET_RAD)
    move_and_wait(hand, target, f"{finger_name} touch")


def run_sequence(hand: MidasHand) -> None:
    """One pass pointer -> middle -> ring, then back to zero (used by demo.py)."""
    target = np.zeros(len(hand.motor_ids))
    prev_finger = None

    for finger_name in SEQUENCE:
        touch(hand, target, finger_name, prev_finger)
        prev_finger = finger_name

    print("Returning to zero.")
    move_and_wait(hand, np.zeros(len(hand.motor_ids)), "all → zero")


def run_back_and_forth(hand: MidasHand, cycles: int | None = None) -> None:
    """Touch pointer, middle, ring, middle, pointer, ... without returning to zero in between.

    One cycle is the round trip pointer -> ring -> back toward pointer; the run ends on the
    pointer and then goes to zero. cycles=None repeats until Ctrl+C.
    """
    # pointer, middle, ring, middle (the next cycle starts at pointer again)
    loop = SEQUENCE + SEQUENCE[-2:0:-1]
    target = np.zeros(len(hand.motor_ids))
    prev_finger = None
    cycle = 0
    try:
        while cycles is None or cycle < cycles:
            print(f"Cycle {cycle + 1}" + (f"/{cycles}" if cycles is not None else ""))
            for finger_name in loop:
                touch(hand, target, finger_name, prev_finger)
                prev_finger = finger_name
            cycle += 1
        touch(hand, target, SEQUENCE[0], prev_finger)  # finish the round trip on the pointer
    finally:
        print("Returning to zero.")
        move_and_wait(hand, np.zeros(len(hand.motor_ids)), "all → zero")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand-port", default=None, help="Serial port for Dynamixel hand (auto-detected if omitted)")
    parser.add_argument("--cycles", type=int, default=None,
                        help="Round trips pointer -> ring -> pointer (default: until Ctrl+C)")
    parser.add_argument("--once", action="store_true",
                        help="Single pass pointer -> middle -> ring, then zero (previous behaviour)")
    args = parser.parse_args()

    hand: MidasHand | None = None
    try:
        hand = MidasHand(load_config(args.hand_port))
        print(f"Hand connected on {hand.port}")

        hand.configure(enable_torque=False)

        hand.enable_torque()

        hand.set_motion_profile(
            profile_velocity_rad_s=7.5,
            profile_acceleration_rad_s2=50.0,
            motor_ids=hand.motor_ids,
        )

        if args.once:
            run_sequence(hand)
        else:
            run_back_and_forth(hand, args.cycles)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("Disabling torque. Please wait...")
        if hand is not None:
            hand.shutdown()


if __name__ == "__main__":
    main()
