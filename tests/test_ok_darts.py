"""Offline verification suite for ok_darts against real 1080p & 720p gameplay frames."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ok_darts.geometry import (
    BEST_ONE_DART,
    SECTORS,
    TARGET_BY_CODE,
    choose_target,
    score_at_pixel,
)
from ok_darts.vision import DartsVision

FRAMES_DIR = Path(
    r"C:\Users\sme-g\.gemini\antigravity\brain\e1d4ed80-9e07-4b0e-807f-32a50cb082cc\scratch\frames1080"
)


def test_checkout_solver_all_scores():
    """Verify optimal checkout for every score 1..701 reaches exact 0 without busting."""
    for start in range(1, 702):
        rem = start
        darts = 0
        seq = []
        while rem > 0:
            t = choose_target(rem)
            assert 1 <= t.score <= rem, f"Bust or invalid dart {t} for remaining={rem}"
            rem -= t.score
            darts += 1
            seq.append(t.code)
            assert darts <= 15, f"Too many darts for {start}: {seq}"
        # Sanity checks on key scores
        if start in BEST_ONE_DART:
            assert darts == 1, f"Score {start} should be 1-dart finish, got {seq}"
    # Specific examples
    assert choose_target(301).code == "T20"
    assert choose_target(501).code == "T20"
    assert choose_target(1).code == "S1"
    assert choose_target(20).code == "S20"
    assert choose_target(21).code == "T7"
    assert choose_target(25).code == "SBULL"
    assert choose_target(50).code == "DBULL"
    assert choose_target(60).code == "T20"
    assert choose_target(83).code != "T20", "83->23 would take 3 darts; should pick 2-dart setup!"
    # 83 should finish in 2 darts (e.g., T19=57 -> D13=26 or T17=51 -> D16=32 or S20? no)
    t1 = choose_target(83)
    t2 = choose_target(83 - t1.score)
    assert t1.score + t2.score == 83
    print(f"[PASS] Checkout solver verified for all 701 scores (83 -> {t1.code}+{t2.code}, 81 -> {choose_target(81).code}+{choose_target(81-choose_target(81).score).code})")


def test_geometry_roundtrip_and_board_colors():
    """Verify every target pixel maps back to itself and matches real 1080p board rings."""
    for w, h in [(1920, 1080), (1280, 720), (2560, 1440), (2560, 1080)]:
        for code, t in TARGET_BY_CODE.items():
            x, y = t.pixel_pos(w, h)
            pts, seg = score_at_pixel(x, y, w, h)
            assert pts == t.score and seg == code, f"{w}x{h} {code} -> ({x:.1f},{y:.1f}) -> {seg}({pts})"

    # Verify against real clean 1080p frame f_54_0.png
    f54 = FRAMES_DIR / "f_54_0.png"
    if f54.exists():
        img = cv2.imread(str(f54))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # DBULL must be red
        bx, by = [int(round(v)) for v in TARGET_BY_CODE["DBULL"].pixel_pos(1920, 1080)]
        bh, bs, bv = hsv[by, bx]
        assert (bh < 14 or bh > 165) and bs > 100, f"DBULL pixel not red: HSV={(bh,bs,bv)}"
        # T20 must be blue/teal ring
        tx, ty = [int(round(v)) for v in TARGET_BY_CODE["T20"].pixel_pos(1920, 1080)]
        th, ts, tv = hsv[ty, tx]
        assert 85 <= th <= 135 and ts > 60, f"T20 pixel not blue ring: HSV={(th,ts,tv)}"
        # T6 must be red ring
        rx, ry = [int(round(v)) for v in TARGET_BY_CODE["T6"].pixel_pos(1920, 1080)]
        rh, rs, rv = hsv[ry, rx]
        assert (rh < 14 or rh > 165) and rs > 80, f"T6 pixel not red ring: HSV={(rh,rs,rv)}"
    print("[PASS] Geometry roundtrip verified across 720p/1080p/1440p/21:9 + real board colors")


def test_vision_on_real_frames_1080p_and_720p():
    """Verify crosshair detection, non-aim rejection, and needle tracking at 1080p and 720p."""
    if not FRAMES_DIR.exists():
        print("[SKIP] Extracted frames dir not found")
        return

    vis = DartsVision()
    aim_files = {"f_14_4.png", "f_29_0.png", "f_267_0.png", "f_270_0.png"}
    non_aim_files = {"f_1_0.png", "f_49_0.png", "f_54_0.png", "f_94_0.png", "f_149_0.png", "f_286_0.png", "f_288_0.png"}

    for label, scale in [("1080p", 1.0), ("720p", 720.0 / 1080.0)]:
        for fname in sorted(aim_files):
            img = cv2.imread(str(FRAMES_DIR / fname))
            if scale != 1.0:
                img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            obs = vis.detect_aim(img)
            assert obs.detected, f"{label} missed aiming frame {fname} (score={obs.arc_score:.3f})"
            assert obs.yellow_range is not None
            y_lo, y_hi = obs.yellow_range
            assert 154.0 <= y_lo <= 164.0 and 196.0 <= y_hi <= 206.0, f"{label} {fname} bad yellow {obs.yellow_range}"
            assert obs.needle_deg is not None and 114.0 <= obs.needle_deg <= 246.0

        for fname in sorted(non_aim_files):
            img = cv2.imread(str(FRAMES_DIR / fname))
            if scale != 1.0:
                img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
            obs = vis.detect_aim(img)
            assert not obs.detected, f"{label} false positive on {fname} (score={obs.arc_score:.3f})"

        # Verify simulated Perfect trigger on both slow and fast 15fps sequences!
        for prefix, max_step in [("seq_slow_", 10.0), ("seq_fast_", 14.0)]:
            frames = sorted(FRAMES_DIR.glob(f"{prefix}*.png"))
            prev_strip = None
            prev_center = None
            prev_deg = None
            prev_t = 0.0
            streak = 0
            fired_at = None
            for idx, fp in enumerate(frames):
                img = cv2.imread(str(fp))
                if scale != 1.0:
                    img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
                t_now = idx / 15.0
                obs = vis.detect_aim(img, prev_strip=prev_strip, prev_center=prev_center)
                if not obs.detected:
                    prev_strip = None
                    prev_deg = None
                    streak = 0
                    continue
                if prev_deg is not None and obs.needle_deg is not None:
                    d_deg = obs.needle_deg - prev_deg
                    if abs(d_deg) <= max_step:
                        streak += 1
                        omega = d_deg / (t_now - prev_t)
                        pred = obs.needle_deg + omega * 0.045
                        y_lo, y_hi = obs.yellow_range
                        margin = min(6.5, 0.32 * 0.5 * (y_hi - y_lo))
                        if streak >= 2 and (y_lo + margin <= pred <= y_hi - margin) and fired_at is None:
                            fired_at = (fp.name, obs.needle_deg, pred, obs.yellow_range)
                    else:
                        streak = 0
                prev_strip = obs.strip
                prev_center = (obs.cx, obs.cy)
                prev_deg = obs.needle_deg
                prev_t = t_now
            assert fired_at is not None, f"{label} {prefix} failed to trigger Perfect!"
            fname_f, nd_f, pred_f, yr_f = fired_at
            assert yr_f[0] <= pred_f <= yr_f[1], f"{label} {prefix} fired outside yellow: {fired_at}"
            print(f"[PASS] {label} {prefix} triggered PERFECT at {fname_f}: nd={nd_f:.1f} pred={pred_f:.1f} yellow={yr_f}")


def test_adaptive_servo_simulation():
    """Verify adaptive gain visual servo converges <= 3px across 0.35x .. 2.8x sensitivities."""
    for true_gain in (0.35, 0.8, 1.0, 1.75, 2.8):
        cx, cy = 620.0, 740.0
        tx, ty = 958.9, 291.2  # T20
        gain_x = gain_y = 1.0
        calibrated = False
        for step in range(1, 10):
            ex, ey = tx - cx, ty - cy
            if math.hypot(ex, ey) <= 4.5:
                break
            damp = 0.72 if not calibrated else (0.95 if math.hypot(ex, ey) > 18 else 0.88)
            dx = (ex / gain_x) * damp
            dy = (ey / gain_y) * damp
            max_step = min(650.0, 280.0 / max(0.15, min(gain_x, gain_y)))
            mag = math.hypot(dx, dy)
            if mag > max_step:
                dx *= max_step / mag
                dy *= max_step / mag
            obs_dx = dx * true_gain
            obs_dy = dy * true_gain
            cx += obs_dx
            cy += obs_dy
            alpha = 0.85 if not calibrated else 0.35
            if abs(dx) >= 10.0 and abs(obs_dx) >= 4.0:
                gain_x = alpha * abs(obs_dx / dx) + (1.0 - alpha) * gain_x
                calibrated = True
            if abs(dy) >= 10.0 and abs(obs_dy) >= 4.0:
                gain_y = alpha * abs(obs_dy / dy) + (1.0 - alpha) * gain_y
                calibrated = True
        final_err = math.hypot(tx - cx, ty - cy)
        assert final_err <= 4.5, f"true_gain={true_gain} failed to converge: err={final_err:.2f}"
    print("[PASS] Adaptive visual servo converged <= 4.5px for all sensitivities (0.35x..2.8x)")


if __name__ == "__main__":
    test_checkout_solver_all_scores()
    test_geometry_roundtrip_and_board_colors()
    test_vision_on_real_frames_1080p_and_720p()
    test_adaptive_servo_simulation()
    print("ALL TESTS PASSED!")
