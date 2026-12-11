"""Interactive demo: press a key to run a motion, ESC to stop it.

Keys::

    k     Kapandji sequence (index -> middle -> ring thumb sweeps)
    t     Finger touch, back and forth (pointer, middle, ring, middle, ...) until ESC
    v     V sign (ring curled, thumb tucked, index/middle V with two snips)
    w     Finger wave (thumb -> ring curl and open, twice)
    b     Backdrive grasp: lower the P and D gains, close into a power grasp and
          hold so the fingers can be pushed by hand
    ESC   Stop the running mode (or release the backdrive grasp)
    q     Quit (Ctrl+C also works, at any time)

Every mode ends by returning all motors to zero, whether it finished or was
stopped with ESC. Other keys pressed while a mode is running are ignored.

Usage::

    python examples/demo.py
    python examples/demo.py --hand-port /dev/ttyUSB0
    python examples/demo.py --backdrive-kp 50 --backdrive-kd 0

For live tactile visualization, run
``python -m midas_hand_api.tactile.paxini_tactile_qt`` in a separate terminal.
"""

import argparse
import contextlib
import itertools
import select
import sys
import termios
import time
import tty

import numpy as np

import finger_touch
import kapandji_test as kapandji
import scripted_motions
from midas_hand_api import DEFAULT_CONFIG_PATH, HandConfig, MidasHand


ESC = "\x1b"

PROFILE_VELOCITY_RAD_S = 3.5
PROFILE_ACCELERATION_RAD_S2 = 30.0
TOUCH_PROFILE_VELOCITY_RAD_S = 7.5  # same as finger_touch.py
TOUCH_PROFILE_ACCELERATION_RAD_S2 = 75.0
MOVE_TIMEOUT_S = 6.0
POLL_INTERVAL_S = 0.01

# Backdrive grasp. Pose is a first guess inside the config joint limits: tune on hardware.
BACKDRIVE_KP_DEFAULT = 100  # raw Dynamixel position P gain (config default is 800)
BACKDRIVE_KD_DEFAULT = 50  # raw Dynamixel position D gain (config default is 500)
GRASP_PROFILE_VELOCITY_RAD_S = 1.5
GRASP_PROFILE_ACCELERATION_RAD_S2 = 10.0
GRASP_FINGER_RAD = np.array([-1.0, -1.3, 0.0])  # PIP, MCP flex, MCP abduct
GRASP_THUMB_RAD = np.array([0.0, -0.6, 0.3, 1.2])
GRASP_STATUS_HZ = 10.0

# V sign / wave: streamed at STREAM_RATE_HZ with the motion profile off.
STREAM_RATE_HZ = 50.0


class Stopped(Exception):
    """ESC was pressed while a mode was running."""


def load_config(hand_port: str | None) -> HandConfig:
    cfg = HandConfig.load(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else HandConfig()
    if hand_port:
        from dataclasses import replace
        cfg = replace(cfg, port=hand_port)
    return cfg


# ---------------------------------------------------------------------------
# Keyboard
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def cbreak():
    """Single-key input without Enter or echo; Ctrl+C still raises KeyboardInterrupt."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_key() -> str:
    """Block until a single key is pressed."""
    with cbreak():
        return sys.stdin.read(1)


def check_esc(timeout_s: float = 0.0) -> None:
    """Raise Stopped if ESC arrives within timeout_s (call inside cbreak()); drop other keys."""
    deadline = time.monotonic() + timeout_s
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], max(0.0, deadline - time.monotonic()))
        if not ready:
            return
        if sys.stdin.read(1) == ESC:
            raise Stopped
        if time.monotonic() >= deadline:
            return


def flush_input() -> None:
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)


# ---------------------------------------------------------------------------
# Motion helpers
# ---------------------------------------------------------------------------

def goto(
    hand: MidasHand,
    target: np.ndarray,
    label: str,
    tolerance_rad: float = 0.1,
    velocity_threshold_rad_s: float = 0.05,
    stoppable: bool = True,
) -> None:
    """Command target and wait until it is reached, checking for ESC while waiting."""
    print(f"  -> {label}")
    hand.set_positions(target, clip=True)
    goal = hand.clip_positions(target)
    deadline = time.monotonic() + MOVE_TIMEOUT_S
    while time.monotonic() < deadline:
        pos, vel = hand.read_pos_vel()
        if np.all(np.abs(goal - pos) <= tolerance_rad) and np.all(np.abs(vel) <= velocity_threshold_rad_s):
            return
        if stoppable:
            check_esc(POLL_INTERVAL_S)
        else:
            time.sleep(POLL_INTERVAL_S)
    print(f"    Warning: {label} not reached within {MOVE_TIMEOUT_S:.0f} s.")


def pause(seconds: float) -> None:
    check_esc(seconds)


def return_to_zero(hand: MidasHand) -> None:
    """Restore the normal profile and go to zero; not stoppable by ESC."""
    hand.set_motion_profile(
        profile_velocity_rad_s=PROFILE_VELOCITY_RAD_S,
        profile_acceleration_rad_s2=PROFILE_ACCELERATION_RAD_S2,
        motor_ids=hand.motor_ids,
    )
    goto(hand, np.zeros(len(hand.motor_ids)), "all → zero",
         tolerance_rad=0.2, velocity_threshold_rad_s=0.1, stoppable=False)


# ---------------------------------------------------------------------------
# Modes (each leaves the hand wherever it is; the caller returns it to zero)
# ---------------------------------------------------------------------------

def run_kapandji(hand: MidasHand) -> None:
    print("\n=== Kapandji sequence ===")
    target = np.zeros(len(hand.motor_ids))
    previous_finger = None

    for finger in ("index", "middle", "ring"):
        if previous_finger is not None:
            kapandji.set_motor_targets(hand, target, kapandji.FINGER_IDS[previous_finger], np.zeros(3))
            hand.set_positions(target, clip=True)
            pause(0.1)

        kapandji.set_motor_targets(hand, target, kapandji.FINGER_IDS[finger], kapandji.FINGER_TARGET_RAD)
        for i, thumb_target in enumerate(kapandji.THUMB_TARGETS_RAD[finger]):
            kapandji.set_motor_targets(hand, target, kapandji.THUMB_IDS, thumb_target)
            goto(hand, target, f"{finger} waypoint {i + 1}")
            pause(0.1)
        previous_finger = finger


def run_touch(hand: MidasHand) -> None:
    """Touch pointer, middle, ring, middle, pointer, ... until ESC."""
    print("\n=== Finger touch (ESC to stop) ===")
    hand.set_motion_profile(
        profile_velocity_rad_s=TOUCH_PROFILE_VELOCITY_RAD_S,
        profile_acceleration_rad_s2=TOUCH_PROFILE_ACCELERATION_RAD_S2,
        motor_ids=hand.motor_ids,
    )
    seq = finger_touch.SEQUENCE
    loop = seq + seq[-2:0:-1]  # pointer, middle, ring, middle; the next cycle starts at pointer
    target = np.zeros(len(hand.motor_ids))
    previous_finger = None

    for cycle in itertools.count(1):
        print(f"Cycle {cycle}")
        for finger in loop:
            if previous_finger is not None:
                finger_touch.set_targets(target, hand, finger_touch.FINGER_IDS[previous_finger], np.zeros(3))
            finger_touch.set_targets(target, hand, finger_touch.THUMB_IDS, finger_touch.THUMB_TOUCH[finger])
            finger_touch.set_targets(target, hand, finger_touch.FINGER_IDS[finger], finger_touch.FINGER_TARGET_RAD)
            goto(hand, target, f"{finger} touch", tolerance_rad=0.2, velocity_threshold_rad_s=0.1)
            previous_finger = finger


def stream(hand: MidasHand, traj: np.ndarray) -> None:
    """Send traj[k] every 1/STREAM_RATE_HZ s; ESC raises Stopped."""
    dt = 1.0 / STREAM_RATE_HZ
    t_next = time.perf_counter()
    for q in traj:
        hand.set_positions(q, clip=True)
        t_next += dt
        check_esc(max(0.0, t_next - time.perf_counter()))


def run_scripted(hand: MidasHand, name: str) -> None:
    """Play a scripted trajectory (ESC stops it; the caller returns to zero)."""
    traj = scripted_motions.MOTIONS[name](STREAM_RATE_HZ)
    print(f"\n=== {name} ({len(traj) / STREAM_RATE_HZ:.1f} s) ===")
    goto(hand, traj[0], "start pose", tolerance_rad=0.1, velocity_threshold_rad_s=0.1)
    hand.set_motion_profile(profile_velocity_rad_s=0.0, profile_acceleration_rad_s2=0.0,
                            motor_ids=hand.motor_ids)
    stream(hand, traj)


def grasp_target(hand: MidasHand) -> np.ndarray:
    target = np.zeros(len(hand.motor_ids))
    finger_touch.set_targets(target, hand, finger_touch.THUMB_IDS, GRASP_THUMB_RAD)
    for finger_ids in finger_touch.FINGER_IDS.values():
        finger_touch.set_targets(target, hand, finger_ids, GRASP_FINGER_RAD)
    return hand.clip_positions(target)


def run_backdrive_grasp(hand: MidasHand, kp: int, kd: int) -> None:
    """Close into a grasp with low P/D gains and hold until ESC, streaming how far each finger is pushed."""
    cfg = hand.config
    print(f"\n=== Backdrive grasp (P {cfg.position_p_gain} -> {kp}, D {cfg.position_d_gain} -> {kd}) ===")
    target = grasp_target(hand)
    groups = {"thumb": finger_touch.THUMB_IDS, **finger_touch.FINGER_IDS}
    group_idx = {name: [hand.motor_ids.index(m) for m in ids] for name, ids in groups.items()}

    hand.set_gains(p=kp, d=kd)
    try:
        hand.set_motion_profile(
            profile_velocity_rad_s=GRASP_PROFILE_VELOCITY_RAD_S,
            profile_acceleration_rad_s2=GRASP_PROFILE_ACCELERATION_RAD_S2,
            motor_ids=hand.motor_ids,
        )
        goto(hand, target, "grasp", tolerance_rad=0.2, velocity_threshold_rad_s=0.1)

        print("Holding. Push the fingers by hand; press ESC to release.")
        print("  max |error| rad / max |current| mA per group (peak since grasp in brackets)")
        peak_err = {name: 0.0 for name in groups}
        try:
            while True:
                pos, _vel, cur = hand.read_pos_vel_cur()
                err = np.abs(pos - target)
                cur = np.abs(cur)
                fields = []
                for name, idx in group_idx.items():
                    e = float(err[idx].max())
                    peak_err[name] = max(peak_err[name], e)
                    fields.append(f"{name} {e:.2f}[{peak_err[name]:.2f}] {cur[idx].max():4.0f}mA")
                print("\r  " + " | ".join(fields), end="", flush=True)
                check_esc(1.0 / GRASP_STATUS_HZ)
        finally:
            print()
    finally:
        print("Restoring gains.")
        hand.set_gains(p=cfg.position_p_gain, d=cfg.position_d_gain)


def print_help() -> None:
    print("\n[k] Kapandji   [t] Touch   [v] V sign   [w] Wave   [b] Backdrive grasp   [ESC] Stop   [q] Quit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand-port", default=None, help="Dynamixel hand port (auto-detected if omitted)")
    parser.add_argument("--backdrive-kp", type=int, default=BACKDRIVE_KP_DEFAULT,
                        help=f"Position P gain during the backdrive grasp (default {BACKDRIVE_KP_DEFAULT})")
    parser.add_argument("--backdrive-kd", type=int, default=BACKDRIVE_KD_DEFAULT,
                        help=f"Position D gain during the backdrive grasp (default {BACKDRIVE_KD_DEFAULT})")
    args = parser.parse_args()

    actions = {
        "k": ("Kapandji", run_kapandji),
        "t": ("Finger touch", run_touch),
        "v": ("V sign", lambda hand: run_scripted(hand, "v")),
        "w": ("Wave", lambda hand: run_scripted(hand, "wave")),
        "b": ("Backdrive grasp", lambda hand: run_backdrive_grasp(hand, args.backdrive_kp, args.backdrive_kd)),
    }

    if not sys.stdin.isatty():
        sys.exit("demo.py needs an interactive terminal for key input.")

    hand: MidasHand | None = None
    try:
        hand = MidasHand(load_config(args.hand_port))
        print(f"Hand connected on {hand.port}")

        hand.configure(enable_torque=False)
        hand.enable_torque()
        time.sleep(1.0)

        while True:
            print_help()
            key = read_key().lower()

            if key == "q":
                break
            if key not in actions:
                continue

            name, action = actions[key]
            hand.set_motion_profile(
                profile_velocity_rad_s=PROFILE_VELOCITY_RAD_S,
                profile_acceleration_rad_s2=PROFILE_ACCELERATION_RAD_S2,
                motor_ids=hand.motor_ids,
            )
            with cbreak():
                try:
                    action(hand)
                    print(f"{name} done.")
                except Stopped:
                    print(f"\n{name} stopped (ESC).")
                print("Returning to zero.")
                return_to_zero(hand)
            flush_input()

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("Disabling torque. Please wait...")
        if hand is not None:
            hand.shutdown()


if __name__ == "__main__":
    main()
