"""Fast fingertip-to-fingertip touches: thumb -> index, middle, ring, middle, index, ...

The thumb tip meets the very end of each fingertip (the last ~5-8 mm of both distal links, pads
facing). The poses and the paths between them come from touch_1x_plan.json, made in the MIDAS_RL sim
by scripts/plan_touch_1x.py:

* every touch is approached head-on from a pre-touch pose ~20 mm away;
* between touches the thumb lifts over the fingers (hover poses, fingers straight); every segment
  between waypoints keeps the thumb, fingers and palm apart (>= 2 mm between the collision hulls, which
  are themselves ~1 mm outside the parts) even if the motors drift apart in time by 30 % of the
  segment, overshoot by 15 % or stop up to tol_rad short of a waypoint.

This script keeps the assumptions that guarantee holds under: it streams each segment as a
minimum-jerk blend (all motors start and stop together) at --rate Hz with the motion profile off,
lasting at least --min-seg (0.3 s; in the sim, with the identified actuators and 15 ms dead time,
that keeps the motors within 20 % of each other and the overshoot under 10 %), and starts the next
segment only once every motor is within tol_rad of the waypoint (0.04 rad before a final approach).
--speed sets the peak joint speed; the motors top out near 7 rad/s. At 7 rad/s a touch takes ~1.9 s
(~1.5 s with --min-seg 0.15, which also stayed collision-free in the sim).

Usage::

    python examples/touch_1x.py                    # until Ctrl+C
    python examples/touch_1x.py --speed 7          # fastest within the plan's margins
    python examples/touch_1x.py --speed 7 --min-seg 0.15   # faster; checked only in the sim
    python examples/touch_1x.py --cycles 3 --hold 0.3
    python examples/touch_1x.py --reach 1.05       # press a little further if the tips just miss
    python examples/touch_1x.py --dry-run          # print the plan and timing, no hardware

Ctrl+C goes back the way it came to the last touch, then home (fingers straight, thumb out), and
disables the torque. A second Ctrl+C disables the torque at once.
"""

import argparse
import json
import pathlib
import time
from dataclasses import replace

import numpy as np

from midas_hand_api import DEFAULT_CONFIG_PATH, HandConfig, MidasHand

PLAN_PATH = pathlib.Path(__file__).with_name("touch_1x_plan.json")
SEQUENCE = ("index", "middle", "ring", "middle")
MAX_SPEED = 7.0           # rad/s, about the motors' top speed
SETTLE_TIMEOUT_S = 1.0


class Plan:
    def __init__(self, path: pathlib.Path, reach: float = 1.0):
        doc = json.loads(path.read_text())
        self.poses = {k: np.asarray(v, dtype=float) for k, v in doc["poses"].items()}
        self.paths = doc["paths"]
        self.tol = float(doc["tol_rad"])
        self.approach_tol = float(doc["approach_tol_rad"])
        self.min_segment = float(doc["min_segment_s"])
        if reach != 1.0:
            # move each touch target along its approach line (pre -> touch)
            for name in [n for n in self.poses if n.endswith("_touch")]:
                pre = self.poses[name.replace("_touch", "_pre")]
                self.poses[name] = pre + reach * (self.poses[name] - pre)

    def tol_for(self, name: str) -> float:
        return self.approach_tol if name.endswith("_pre") else self.tol

    def leg(self, a: str, b: str) -> list[str]:
        return self.paths[f"{a}>{b}"]


def segment_time(q0: np.ndarray, q1: np.ndarray, speed: float, min_segment: float) -> float:
    """Minimum-jerk duration whose peak joint speed is `speed` (peak = 1.875 * distance / T), at least
    min_segment: the hand's position loop is only ~6 Hz, and shorter segments let the motors drift apart
    in time by more than the plan allows for."""
    return max(min_segment, 1.875 * float(np.abs(q1 - q0).max()) / speed)


def load_config(hand_port: str | None) -> HandConfig:
    if not DEFAULT_CONFIG_PATH.exists():
        # HandConfig() defaults have zero home offsets: targets would be raw encoder angles
        raise SystemExit(f"No hand calibration at {DEFAULT_CONFIG_PATH}: home the hand first.")
    cfg = HandConfig.load(DEFAULT_CONFIG_PATH)
    return replace(cfg, port=hand_port) if hand_port else cfg


class Runner:
    def __init__(self, hand: MidasHand, plan: Plan, speed: float, rate: float, hold: float, min_segment: float):
        self.hand, self.plan = hand, plan
        self.speed, self.dt, self.hold, self.min_segment = speed, 1.0 / rate, hold, min_segment
        self.cmd = np.zeros(len(hand.motor_ids))   # last commanded target
        self.trail: list[str] = []                 # waypoints since the last touch (or home), oldest first
        self.late = 0

    def stream_to(self, q_goal: np.ndarray, speed: float) -> None:
        """Minimum-jerk blend from the last command to q_goal, one command every dt."""
        q0 = self.cmd.copy()
        n = max(1, int(np.ceil(segment_time(q0, q_goal, speed, self.min_segment) / self.dt)))
        t_next = time.perf_counter()
        for i in range(1, n + 1):
            s = i / n
            w = 10 * s**3 - 15 * s**4 + 6 * s**5
            self.cmd = q0 + w * (q_goal - q0)
            self.hand.set_positions(self.cmd, clip=True)
            t_next += self.dt
            wait = t_next - time.perf_counter()
            self.late += wait < -self.dt
            if wait > 0:
                time.sleep(wait)

    def settle(self, name: str) -> None:
        """Wait until every motor is within the waypoint's tolerance (a touch may also stall in contact)."""
        goal, tol = self.plan.poses[name], self.plan.tol_for(name)
        deadline = time.perf_counter() + SETTLE_TIMEOUT_S
        while True:
            pos, vel, _cur = self.hand.read_pos_vel_cur()
            err = np.abs(np.asarray(pos) - goal)
            if err.max() <= tol:
                return
            if name.endswith("_touch") and np.abs(np.asarray(vel)).max() < 0.2:
                return                               # tips pressing on each other
            if time.perf_counter() > deadline:
                worst = int(np.argmax(err))
                raise RuntimeError(f"{name}: motor {self.hand.motor_ids[worst]} still {err[worst]:.3f} rad "
                                   f"off after {SETTLE_TIMEOUT_S:.1f} s (blocked?)")

    def go(self, name: str, speed: float | None = None) -> None:
        self.stream_to(self.plan.poses[name], speed or self.speed)
        self.settle(name)
        if name.endswith("_touch") or name == "home":
            self.trail = [name]
        else:
            self.trail.append(name)

    def leg(self, a: str, b: str) -> None:
        for name in self.plan.leg(a, b):
            self.go(name)
            if name.endswith("_touch"):
                print(f"  touch {b}")
                time.sleep(self.hold)

    def retreat(self, speed: float) -> None:
        """Back along the waypoints since the last touch (or home), then from there to home."""
        print("Returning home.")
        for name in reversed(self.trail):
            self.stream_to(self.plan.poses[name], speed)
            self.settle(name)
        start = self.trail[0] if self.trail else "home"
        if start != "home":
            for name in self.plan.leg(start.removesuffix("_touch"), "home"):
                self.stream_to(self.plan.poses[name], speed)
                self.settle(name)


def run(hand: MidasHand, plan: Plan, args: argparse.Namespace) -> None:
    runner = Runner(hand, plan, args.speed, args.rate, args.hold, args.min_seg)

    # reach home gently with the motion profile on, then stream with it off
    hand.set_positions(hand.read_pos(), clip=False)    # goal = present: enabling torque does not jump
    hand.enable_torque()
    hand.set_motion_profile(profile_velocity_rad_s=1.0, profile_acceleration_rad_s2=5.0)
    home = plan.poses["home"]
    hand.set_positions(home, clip=True)
    if not hand.wait_until_reached(home, tolerance_rad=0.1, timeout_s=8.0):
        raise SystemExit("Home pose not reached (blocked, or wrong home offsets?)")
    runner.cmd = home.copy()
    runner.trail = ["home"]
    hand.set_motion_profile(profile_velocity_rad_s=0.0, profile_acceleration_rad_s2=0.0)

    try:
        at, cycle, touches = "home", 0, 0
        t0 = time.perf_counter()
        print(f"Touching at {args.speed:g} rad/s peak; Ctrl+C to stop.")
        while args.cycles is None or cycle < args.cycles:
            for finger in SEQUENCE:                  # index, middle, ring, middle
                runner.leg(at, finger)
                at = finger
                touches += 1
            cycle += 1
            print(f"Cycle {cycle}{f'/{args.cycles}' if args.cycles else ''}: "
                  f"{(time.perf_counter() - t0) / touches:.2f} s per touch")
        runner.leg(at, "index")                      # finish the round trip on the index
        runner.retreat(min(args.speed, 3.0))
    except KeyboardInterrupt:
        print("\nInterrupted.")
        runner.retreat(min(args.speed, 3.0))
    finally:
        if runner.late:
            print(f"{runner.late} commands were more than one period late")


def dry_run(plan: Plan, args: argparse.Namespace) -> None:
    at, cmd, total, n = "home", plan.poses["home"], 0.0, 0
    order = list(SEQUENCE) * (args.cycles or 1) + ["index", "home"]
    for finger in order:
        names = plan.leg(at, finger)
        t = 0.0
        for name in names:
            t += segment_time(cmd, plan.poses[name], args.speed, args.min_seg)
            cmd = plan.poses[name]
        print(f"{at:>6} -> {finger:<6} {' -> '.join(names)}: {t:.2f} s")
        if finger != "home":
            total += t + args.hold
            n += 1
        at = finger
    print(f"~{total / n:.2f} s per touch at {args.speed:g} rad/s, --min-seg {args.min_seg:g}, --hold {args.hold:g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand-port", default=None, help="Serial port for Dynamixel hand (auto-detected if omitted)")
    parser.add_argument("--plan", type=pathlib.Path, default=PLAN_PATH, help="plan JSON from plan_touch_1x.py")
    parser.add_argument("--speed", type=float, default=7.0, help=f"peak joint speed, rad/s (max {MAX_SPEED:g})")
    parser.add_argument("--rate", type=float, default=100.0, help="command rate while streaming, Hz")
    parser.add_argument("--hold", type=float, default=0.1, help="seconds to stay on each touch")
    parser.add_argument("--cycles", type=int, default=None,
                        help="round trips index -> ring -> index (default: until Ctrl+C)")
    parser.add_argument("--reach", type=float, default=1.0,
                        help="scale of the final approach: >1 presses further (try 1.05-1.2 if the tips miss)")
    parser.add_argument("--min-seg", dest="min_seg", type=float, default=None,
                        help="shortest segment, s (default: the plan's, 0.3; 0.15 also stayed clear in the sim)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and timing; no hardware")
    args = parser.parse_args()
    if not 0 < args.speed <= MAX_SPEED:
        parser.error(f"--speed must be in (0, {MAX_SPEED:g}] rad/s")
    if not 0.8 <= args.reach <= 1.3:
        parser.error("--reach must be in [0.8, 1.3]")

    plan = Plan(args.plan, args.reach)
    if args.min_seg is None:
        args.min_seg = plan.min_segment
    elif args.min_seg < plan.min_segment:
        print(f"Note: --min-seg {args.min_seg:g} s is below the {plan.min_segment:g} s the plan's margins assume.")
    if args.dry_run:
        dry_run(plan, args)
        return

    hand: MidasHand | None = None
    try:
        hand = MidasHand(load_config(args.hand_port))
        print(f"Hand connected on {hand.port}")
        hand.configure(enable_torque=False)
        run(hand, plan, args)
    except KeyboardInterrupt:
        print("\nInterrupted again: disabling torque.")
    finally:
        print("Disabling torque. Please wait...")
        if hand is not None:
            hand.shutdown()


if __name__ == "__main__":
    main()
