"""Calibrated 3D kinematic hand pose synthesizer for all 23 unaccented VSL letters.

Hand bone lengths and MCP anchor coordinates are calibrated directly from real
MediaPipe HandLandmarker detections (normalized to wrist=0, max_dist=1).
Coordinate convention (MediaPipe canonical left-hand / mirrored-right-hand):
  +X : right (thumb side)
  +Y : down  (wrist at bottom, fingers pointing up = -Y)
  -Z : toward camera (palm facing camera)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from features import VSL_LABELS

# Calibrated MediaPipe palm anchors (relative to wrist 0)
PALM_ANCHORS = {
    "thumb": np.array([0.149, -0.129, -0.050], dtype=np.float32),
    "index": np.array([0.133, -0.519, -0.009], dtype=np.float32),
    "middle": np.array([0.026, -0.526, -0.022], dtype=np.float32),
    "ring": np.array([-0.068, -0.491, -0.045], dtype=np.float32),
    "pinky": np.array([-0.162, -0.421, -0.074], dtype=np.float32),
}

# Calibrated MediaPipe phalanx lengths [proximal, middle, distal]
FINGER_LENGTHS = {
    "thumb": (0.191, 0.183, 0.142),
    "index": (0.205, 0.122, 0.107),
    "middle": (0.223, 0.142, 0.119),
    "ring": (0.206, 0.132, 0.112),
    "pinky": (0.161, 0.103, 0.098),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass(frozen=True)
class FingerPose:
    """Flexion (degrees, 0=straight up, + curls toward palm/-Z) and spread (+ toward thumb)."""

    mcp: float = 0.0
    pip: float = 0.0
    dip: float = 0.0
    spread: float = 0.0


@dataclass(frozen=True)
class ThumbPose:
    """Thumb kinematics in degrees.

    abduct: angle in XY plane from -Y toward +X (+ opens outward, - tucks across palm)
    opp:    opposition angle pulling forward toward -Z (palm front)
    mcp:    inward bend at MCP joint (toward -X/-Z)
    ip:     inward bend at IP joint
    """

    abduct: float = 25.0
    opp: float = 15.0
    mcp: float = 10.0
    ip: float = 10.0


@dataclass(frozen=True)
class HandPoseSpec:
    """Full 3D pose specification for one VSL letter."""

    thumb: ThumbPose
    index: FingerPose
    middle: FingerPose
    ring: FingerPose
    pinky: FingerPose
    pitch_x: float = 0.0  # tilt forward/back (deg)
    yaw_y: float = 0.0    # turn left/right for 3/4 view (deg)
    roll_z: float = 0.0   # rotate in image plane (+ clockwise/right, - CCW/left, 180 down)


# Reusable finger presets
STRAIGHT = FingerPose(mcp=4, pip=4, dip=4, spread=0)
FIST = FingerPose(mcp=95, pip=95, dip=55, spread=0)
TIGHT_FIST = FingerPose(mcp=105, pip=100, dip=60, spread=0)
HALF_CURL = FingerPose(mcp=50, pip=55, dip=45, spread=0)
C_ARCH = FingerPose(mcp=35, pip=50, dip=45, spread=0)
O_TOUCH = FingerPose(mcp=65, pip=65, dip=50, spread=0)


# All 23 unaccented Vietnamese Sign Language (VSL) letter specifications
VSL_POSE_SPECS: dict[str, HandPoseSpec] = {
    # A: Compact closed fist, thumb upright against side of index
    "A": HandPoseSpec(
        thumb=ThumbPose(abduct=10, opp=10, mcp=5, ip=5),
        index=TIGHT_FIST,
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
    ),
    # B: 4 fingers straight & together, thumb tucked flat across palm
    "B": HandPoseSpec(
        thumb=ThumbPose(abduct=-48, opp=25, mcp=30, ip=25),
        index=FingerPose(2, 2, 2, spread=-2),
        middle=FingerPose(2, 2, 2, spread=0),
        ring=FingerPose(2, 2, 2, spread=2),
        pinky=FingerPose(2, 2, 2, spread=4),
    ),
    # C: Curved C-arch, palm 3/4 view
    "C": HandPoseSpec(
        thumb=ThumbPose(abduct=45, opp=35, mcp=20, ip=25),
        index=C_ARCH,
        middle=C_ARCH,
        ring=C_ARCH,
        pinky=C_ARCH,
        yaw_y=-35,
    ),
    # D: Index straight UP; middle/ring/pinky curved touching thumb tip (O-ring)
    "D": HandPoseSpec(
        thumb=ThumbPose(abduct=-10, opp=50, mcp=30, ip=25),
        index=FingerPose(3, 3, 3, spread=0),
        middle=O_TOUCH,
        ring=O_TOUCH,
        pinky=O_TOUCH,
        yaw_y=-25,
    ),
    # E: All 4 fingers curled tightly (claw/fist), thumb tucked across lower palm underneath
    "E": HandPoseSpec(
        thumb=ThumbPose(abduct=-52, opp=30, mcp=38, ip=30),
        index=FingerPose(mcp=70, pip=95, dip=70, spread=-2),
        middle=FingerPose(mcp=70, pip=95, dip=70, spread=0),
        ring=FingerPose(mcp=70, pip=95, dip=70, spread=2),
        pinky=FingerPose(mcp=70, pip=95, dip=70, spread=4),
    ),
    # G: Index pointing horizontally sideways, thumb parallel underneath, others curled
    "G": HandPoseSpec(
        thumb=ThumbPose(abduct=18, opp=25, mcp=10, ip=5),
        index=FingerPose(5, 5, 5, spread=0),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-20,
        roll_z=90,
    ),
    # H: Index & middle extended in angled V (3/4 view), ring/pinky curled
    "H": HandPoseSpec(
        thumb=ThumbPose(abduct=-32, opp=32, mcp=28, ip=20),
        index=FingerPose(5, 5, 5, spread=12),
        middle=FingerPose(8, 5, 5, spread=-26),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-35,
        roll_z=15,
    ),
    # I: Pinky straight UP, index/middle/ring curled, thumb across front
    "I": HandPoseSpec(
        thumb=ThumbPose(abduct=-35, opp=30, mcp=25, ip=20),
        index=TIGHT_FIST,
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=FingerPose(3, 3, 3, spread=-4),
    ),
    # K: Index straight UP, middle sticking out sideways (~75 deg), ring/pinky curled
    "K": HandPoseSpec(
        thumb=ThumbPose(abduct=-18, opp=30, mcp=20, ip=15),
        index=FingerPose(5, 5, 5, spread=8),
        middle=FingerPose(mcp=20, pip=5, dip=5, spread=-65),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-20,
    ),
    # L: Index straight UP, thumb extended straight sideways (90 deg L), others curled
    "L": HandPoseSpec(
        thumb=ThumbPose(abduct=78, opp=10, mcp=5, ip=5),
        index=FingerPose(3, 3, 3, spread=0),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
    ),
    # M: 3 fingers (index, middle, ring) pointing straight DOWN together
    "M": HandPoseSpec(
        thumb=ThumbPose(abduct=-45, opp=30, mcp=35, ip=25),
        index=FingerPose(10, 5, 5, spread=-2),
        middle=FingerPose(10, 5, 5, spread=0),
        ring=FingerPose(10, 5, 5, spread=2),
        pinky=TIGHT_FIST,
        pitch_x=15,
        roll_z=180,
    ),
    # N: 2 fingers (index, middle) pointing straight DOWN together
    "N": HandPoseSpec(
        thumb=ThumbPose(abduct=-40, opp=30, mcp=35, ip=25),
        index=FingerPose(10, 5, 5, spread=-2),
        middle=FingerPose(10, 5, 5, spread=2),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        pitch_x=15,
        roll_z=180,
    ),
    # O: All 4 fingers curved touching thumb tip forming a closed O-ring (3/4 view)
    "O": HandPoseSpec(
        thumb=ThumbPose(abduct=18, opp=50, mcp=35, ip=35),
        index=O_TOUCH,
        middle=O_TOUCH,
        ring=O_TOUCH,
        pinky=O_TOUCH,
        yaw_y=-40,
    ),
    # P: Inverted K — index pointing diagonally down-left, middle pointing straight down
    "P": HandPoseSpec(
        thumb=ThumbPose(abduct=-10, opp=30, mcp=20, ip=15),
        index=FingerPose(5, 5, 5, spread=20),
        middle=FingerPose(mcp=25, pip=5, dip=5, spread=-45),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-20,
        roll_z=-135,
    ),
    # Q: Pointing DOWN, index & thumb curved downward toward each other (inverted C-pinch)
    "Q": HandPoseSpec(
        thumb=ThumbPose(abduct=35, opp=35, mcp=25, ip=30),
        index=FingerPose(mcp=35, pip=55, dip=45, spread=0),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-30,
        roll_z=165,
    ),
    # R: Index & middle extended horizontally together pointing sideways (left), others curled
    "R": HandPoseSpec(
        thumb=ThumbPose(abduct=-35, opp=30, mcp=25, ip=20),
        index=FingerPose(5, 5, 5, spread=-3),
        middle=FingerPose(8, 5, 5, spread=3),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=20,
        roll_z=-90,
    ),
    # S (VSL): Horizontal beak/pinch — index curved over extended thumb pointing right
    "S": HandPoseSpec(
        thumb=ThumbPose(abduct=55, opp=25, mcp=10, ip=10),
        index=FingerPose(mcp=45, pip=55, dip=35, spread=8),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-30,
        roll_z=25,
    ),
    # T (VSL): OK sign — index & thumb tips touching in a circle; middle, ring, pinky straight UP
    "T": HandPoseSpec(
        thumb=ThumbPose(abduct=5, opp=48, mcp=32, ip=28),
        index=FingerPose(mcp=60, pip=65, dip=50, spread=-4),
        middle=FingerPose(4, 4, 4, spread=6),
        ring=FingerPose(4, 4, 4, spread=-2),
        pinky=FingerPose(4, 4, 4, spread=-10),
    ),
    # U: Index & middle straight UP tightly together, ring/pinky curled
    "U": HandPoseSpec(
        thumb=ThumbPose(abduct=-35, opp=30, mcp=28, ip=20),
        index=FingerPose(3, 3, 3, spread=-3),
        middle=FingerPose(3, 3, 3, spread=3),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
    ),
    # V: Index & middle straight UP spread apart in V-shape, ring/pinky curled
    "V": HandPoseSpec(
        thumb=ThumbPose(abduct=-35, opp=30, mcp=28, ip=20),
        index=FingerPose(3, 3, 3, spread=16),
        middle=FingerPose(3, 3, 3, spread=-16),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
    ),
    # X: Index finger HOOKED (bent ~85-95 deg at PIP), middle/ring/pinky tightly curled
    "X": HandPoseSpec(
        thumb=ThumbPose(abduct=-22, opp=26, mcp=24, ip=18),
        index=FingerPose(mcp=12, pip=85, dip=62, spread=0),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        yaw_y=-25,
    ),
    # Y: Thumb & pinky extended outward (shaka), index/middle/ring tightly curled
    "Y": HandPoseSpec(
        thumb=ThumbPose(abduct=68, opp=12, mcp=5, ip=5),
        index=TIGHT_FIST,
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=FingerPose(4, 4, 4, spread=-22),
    ),
}


def _rot_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (rot_z @ rot_y @ rot_x).astype(np.float32)


def _finger_chain(anchor: np.ndarray, lengths: tuple[float, float, float], pose: FingerPose) -> list[np.ndarray]:
    """Build 4 points [MCP, PIP, DIP, TIP] for a non-thumb finger."""
    sp = np.deg2rad(pose.spread)
    # Base in-plane direction (up=-Y, rotated toward +X by spread)
    up_dir = np.array([np.sin(sp), -np.cos(sp), 0.0], dtype=np.float32)
    palm_fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    pts = [anchor.copy()]
    cum_flex = 0.0
    for seg_len, flex_deg in zip(lengths, (pose.mcp, pose.pip, pose.dip)):
        cum_flex += np.deg2rad(flex_deg)
        seg_dir = np.cos(cum_flex) * up_dir + np.sin(cum_flex) * palm_fwd
        seg_dir = seg_dir / max(float(np.linalg.norm(seg_dir)), 1e-6)
        pts.append(pts[-1] + seg_len * seg_dir)
    return pts


def _thumb_chain(anchor: np.ndarray, lengths: tuple[float, float, float], pose: ThumbPose) -> list[np.ndarray]:
    """Build 4 points [CMC, MCP, IP, TIP] for the thumb."""
    ab = np.deg2rad(pose.abduct)
    op = np.deg2rad(pose.opp)

    # Initial CMC->MCP direction: from -Y rotated by abduct toward +X, lifted by opp toward -Z
    base_xy = np.array([np.sin(ab), -np.cos(ab), 0.0], dtype=np.float32)
    dir1 = np.cos(op) * base_xy + np.sin(op) * np.array([0.0, 0.0, -1.0], dtype=np.float32)
    dir1 /= max(float(np.linalg.norm(dir1)), 1e-6)

    # Inward bend axis curls thumb toward -X (across palm) and slightly toward -Z
    inward = np.array([-0.85, -0.25, -0.45], dtype=np.float32)
    inward /= float(np.linalg.norm(inward))

    p_cmc = anchor.copy()
    p_mcp = p_cmc + lengths[0] * dir1

    b1 = np.deg2rad(pose.mcp)
    dir2 = np.cos(b1) * dir1 + np.sin(b1) * inward
    dir2 /= max(float(np.linalg.norm(dir2)), 1e-6)
    p_ip = p_mcp + lengths[1] * dir2

    b2 = np.deg2rad(pose.ip)
    dir3 = np.cos(b2) * dir2 + np.sin(b2) * inward
    dir3 /= max(float(np.linalg.norm(dir3)), 1e-6)
    p_tip = p_ip + lengths[2] * dir3

    return [p_cmc, p_mcp, p_ip, p_tip]


def synthesize_pose_coords(
    label: str,
    mirror_x: bool = False,
    rng: np.random.Generator | None = None,
    pose_jitter_deg: float = 0.0,
) -> np.ndarray:
    """Synthesize a (21, 3) float32 hand landmark array for a VSL letter."""
    if label not in VSL_POSE_SPECS:
        raise KeyError(f"Unknown VSL label: {label}")

    spec = VSL_POSE_SPECS[label]

    def jitter_finger(fp: FingerPose) -> FingerPose:
        if rng is None or pose_jitter_deg <= 0.0:
            return fp
        return FingerPose(
            mcp=fp.mcp + float(rng.normal(0.0, pose_jitter_deg)),
            pip=fp.pip + float(rng.normal(0.0, pose_jitter_deg)),
            dip=fp.dip + float(rng.normal(0.0, pose_jitter_deg)),
            spread=fp.spread + float(rng.normal(0.0, pose_jitter_deg * 0.5)),
        )

    def jitter_thumb(tp: ThumbPose) -> ThumbPose:
        if rng is None or pose_jitter_deg <= 0.0:
            return tp
        return ThumbPose(
            abduct=tp.abduct + float(rng.normal(0.0, pose_jitter_deg * 0.7)),
            opp=tp.opp + float(rng.normal(0.0, pose_jitter_deg * 0.7)),
            mcp=tp.mcp + float(rng.normal(0.0, pose_jitter_deg * 0.7)),
            ip=tp.ip + float(rng.normal(0.0, pose_jitter_deg * 0.7)),
        )

    pts = [np.zeros(3, dtype=np.float32)]  # 0: wrist
    pts.extend(_thumb_chain(PALM_ANCHORS["thumb"], FINGER_LENGTHS["thumb"], jitter_thumb(spec.thumb)))
    pts.extend(_finger_chain(PALM_ANCHORS["index"], FINGER_LENGTHS["index"], jitter_finger(spec.index)))
    pts.extend(_finger_chain(PALM_ANCHORS["middle"], FINGER_LENGTHS["middle"], jitter_finger(spec.middle)))
    pts.extend(_finger_chain(PALM_ANCHORS["ring"], FINGER_LENGTHS["ring"], jitter_finger(spec.ring)))
    pts.extend(_finger_chain(PALM_ANCHORS["pinky"], FINGER_LENGTHS["pinky"], jitter_finger(spec.pinky)))

    coords = np.stack(pts, axis=0).astype(np.float32)

    # Apply global hand orientation (pitch_x, yaw_y, roll_z)
    # For X, cover wider natural viewing yaw (0 deg front to -55 deg side-3/4 hook) when randomized
    yaw_y = spec.yaw_y
    if label == "X" and rng is not None and pose_jitter_deg > 0.0:
        yaw_y = float(rng.uniform(-55.0, 5.0))
    rot = _rot_matrix(spec.pitch_x, yaw_y, spec.roll_z)
    coords = coords @ rot.T

    # Mirror X for opposite handedness (Left <-> Right)
    if mirror_x:
        coords[:, 0] = -coords[:, 0]

    return coords


# Non-VSL negative poses (explicitly outside the 22 VSL letters) for UNKNOWN class
UNKNOWN_POSE_SPECS: list[HandPoseSpec] = [
    # 1. Open 5-finger splayed hand (waving / "5")
    HandPoseSpec(
        thumb=ThumbPose(abduct=68, opp=10, mcp=5, ip=5),
        index=FingerPose(4, 4, 4, spread=18),
        middle=FingerPose(4, 4, 4, spread=4),
        ring=FingerPose(4, 4, 4, spread=-10),
        pinky=FingerPose(4, 4, 4, spread=-24),
    ),
    # 2. 4 fingers wide splayed (thumb tucked, unlike tight B)
    HandPoseSpec(
        thumb=ThumbPose(abduct=-42, opp=25, mcp=25, ip=20),
        index=FingerPose(4, 4, 4, spread=20),
        middle=FingerPose(4, 4, 4, spread=6),
        ring=FingerPose(4, 4, 4, spread=-10),
        pinky=FingerPose(4, 4, 4, spread=-26),
    ),
    # 3. W / Number 3 (index + middle + ring up & spread, pinky+thumb curled)
    HandPoseSpec(
        thumb=ThumbPose(abduct=-35, opp=35, mcp=30, ip=25),
        index=FingerPose(4, 4, 4, spread=18),
        middle=FingerPose(4, 4, 4, spread=0),
        ring=FingerPose(4, 4, 4, spread=-18),
        pinky=TIGHT_FIST,
    ),
    # 4. Rock-on / Spider-Man (index + pinky up, middle + ring curled)
    HandPoseSpec(
        thumb=ThumbPose(abduct=55, opp=15, mcp=10, ip=10),
        index=FingerPose(4, 4, 4, spread=12),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=FingerPose(4, 4, 4, spread=-18),
    ),
    # 5. Rock-on with thumb tucked
    HandPoseSpec(
        thumb=ThumbPose(abduct=-32, opp=30, mcp=28, ip=20),
        index=FingerPose(4, 4, 4, spread=10),
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=FingerPose(4, 4, 4, spread=-16),
    ),
    # 6. Relaxed natural resting hand (gentle half-curl, open spread)
    HandPoseSpec(
        thumb=ThumbPose(abduct=40, opp=28, mcp=18, ip=18),
        index=FingerPose(28, 32, 22, spread=10),
        middle=FingerPose(30, 35, 24, spread=2),
        ring=FingerPose(32, 36, 25, spread=-8),
        pinky=FingerPose(34, 38, 26, spread=-16),
        pitch_x=15,
    ),
    # 7. Sideways open flat hand (stop / wave tilted)
    HandPoseSpec(
        thumb=ThumbPose(abduct=62, opp=12, mcp=6, ip=6),
        index=FingerPose(4, 4, 4, spread=14),
        middle=FingerPose(4, 4, 4, spread=3),
        ring=FingerPose(4, 4, 4, spread=-8),
        pinky=FingerPose(4, 4, 4, spread=-20),
        roll_z=75,
    ),
    # 8. Thumbs-up sideways (horizontal fist with thumb straight up)
    HandPoseSpec(
        thumb=ThumbPose(abduct=72, opp=10, mcp=5, ip=5),
        index=TIGHT_FIST,
        middle=TIGHT_FIST,
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
        roll_z=-85,
    ),
    # 9. Middle finger only extended
    HandPoseSpec(
        thumb=ThumbPose(abduct=-30, opp=30, mcp=25, ip=20),
        index=TIGHT_FIST,
        middle=FingerPose(4, 4, 4, spread=0),
        ring=TIGHT_FIST,
        pinky=TIGHT_FIST,
    ),
    # 10. Ring + pinky up only
    HandPoseSpec(
        thumb=ThumbPose(abduct=-25, opp=35, mcp=25, ip=20),
        index=TIGHT_FIST,
        middle=TIGHT_FIST,
        ring=FingerPose(4, 4, 4, spread=5),
        pinky=FingerPose(4, 4, 4, spread=-12),
    ),
    # 11. Claw / spread fingers curved forward
    HandPoseSpec(
        thumb=ThumbPose(abduct=60, opp=45, mcp=25, ip=30),
        index=FingerPose(30, 55, 45, spread=18),
        middle=FingerPose(30, 55, 45, spread=4),
        ring=FingerPose(30, 55, 45, spread=-10),
        pinky=FingerPose(30, 55, 45, spread=-22),
    ),
    # 12. Upside-down open hand (5 fingers pointing down)
    HandPoseSpec(
        thumb=ThumbPose(abduct=60, opp=12, mcp=8, ip=8),
        index=FingerPose(5, 5, 5, spread=14),
        middle=FingerPose(5, 5, 5, spread=3),
        ring=FingerPose(5, 5, 5, spread=-8),
        pinky=FingerPose(5, 5, 5, spread=-18),
        roll_z=175,
    ),
]


def synthesize_unknown_pose_coords(
    rng: np.random.Generator,
    mirror_x: bool = False,
) -> np.ndarray:
    """Synthesize a diverse non-VSL (UNKNOWN) (21, 3) hand pose."""
    if rng.random() < 0.70:
        # Pick one of the explicit non-VSL hand shapes with natural angle jitter
        spec = UNKNOWN_POSE_SPECS[int(rng.integers(0, len(UNKNOWN_POSE_SPECS)))]
        jitter = 7.0

        def jf(fp: FingerPose) -> FingerPose:
            return FingerPose(
                mcp=fp.mcp + float(rng.normal(0.0, jitter)),
                pip=fp.pip + float(rng.normal(0.0, jitter)),
                dip=fp.dip + float(rng.normal(0.0, jitter)),
                spread=fp.spread + float(rng.normal(0.0, jitter * 0.6)),
            )

        tp = ThumbPose(
            abduct=spec.thumb.abduct + float(rng.normal(0.0, jitter)),
            opp=spec.thumb.opp + float(rng.normal(0.0, jitter)),
            mcp=spec.thumb.mcp + float(rng.normal(0.0, jitter)),
            ip=spec.thumb.ip + float(rng.normal(0.0, jitter)),
        )
        pitch = spec.pitch_x + float(rng.uniform(-20.0, 20.0))
        yaw = spec.yaw_y + float(rng.uniform(-30.0, 30.0))
        roll = spec.roll_z + float(rng.uniform(-25.0, 25.0))
        f_idx, f_mid, f_rng, f_pnk = jf(spec.index), jf(spec.middle), jf(spec.ring), jf(spec.pinky)
    else:
        # Random transition / unstructured non-sign hand shape
        def rand_f() -> FingerPose:
            return FingerPose(
                mcp=float(rng.uniform(0.0, 105.0)),
                pip=float(rng.uniform(0.0, 105.0)),
                dip=float(rng.uniform(0.0, 75.0)),
                spread=float(rng.uniform(-25.0, 25.0)),
            )

        tp = ThumbPose(
            abduct=float(rng.uniform(-50.0, 75.0)),
            opp=float(rng.uniform(0.0, 55.0)),
            mcp=float(rng.uniform(0.0, 40.0)),
            ip=float(rng.uniform(0.0, 40.0)),
        )
        f_idx, f_mid, f_rng, f_pnk = rand_f(), rand_f(), rand_f(), rand_f()
        pitch = float(rng.uniform(-35.0, 35.0))
        yaw = float(rng.uniform(-50.0, 50.0))
        roll = float(rng.uniform(-180.0, 180.0))

    pts = [np.zeros(3, dtype=np.float32)]
    pts.extend(_thumb_chain(PALM_ANCHORS["thumb"], FINGER_LENGTHS["thumb"], tp))
    pts.extend(_finger_chain(PALM_ANCHORS["index"], FINGER_LENGTHS["index"], f_idx))
    pts.extend(_finger_chain(PALM_ANCHORS["middle"], FINGER_LENGTHS["middle"], f_mid))
    pts.extend(_finger_chain(PALM_ANCHORS["ring"], FINGER_LENGTHS["ring"], f_rng))
    pts.extend(_finger_chain(PALM_ANCHORS["pinky"], FINGER_LENGTHS["pinky"], f_pnk))

    coords = np.stack(pts, axis=0).astype(np.float32)
    coords = coords @ _rot_matrix(pitch, yaw, roll).T
    if mirror_x:
        coords[:, 0] = -coords[:, 0]
    return coords


def render_preview_grid(out_path: Path) -> None:
    """Render all 23 synthesized 3D VSL poses into a 4x6 preview image for visual inspection."""
    cell_w, cell_h = 180, 190
    rows, cols = 4, 6
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 248, dtype=np.uint8)

    for idx, label in enumerate(VSL_LABELS):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (200, 200, 200), 1)

        coords = synthesize_pose_coords(label, mirror_x=False)
        # Normalize 2D projection into cell box
        xy = coords[:, :2]
        min_xy = xy.min(axis=0)
        max_xy = xy.max(axis=0)
        span = max(float(np.max(max_xy - min_xy)), 1e-4)
        scale = 115.0 / span
        center = (min_xy + max_xy) / 2.0

        proj = []
        for p in xy:
            px = int(x0 + cell_w * 0.5 + (p[0] - center[0]) * scale)
            py = int(y0 + cell_h * 0.46 + (p[1] - center[1]) * scale)
            proj.append((px, py))

        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, proj[a], proj[b], (40, 145, 110), 2, cv2.LINE_AA)
        for j, (px, py) in enumerate(proj):
            color = (0, 0, 220) if j == 0 else ((200, 80, 0) if j in (4, 8, 12, 16, 20) else (60, 120, 200))
            cv2.circle(canvas, (px, py), 4 if j in (0, 4, 8, 12, 16, 20) else 3, color, -1, cv2.LINE_AA)

        disp = "DD (D-)" if label == "DD" else label
        cv2.putText(
            canvas,
            disp,
            (x0 + 10, y0 + cell_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    out_path.write_bytes(buf.tobytes())


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "assets" / "vsl_3d_preview.png"
    render_preview_grid(out)
    print(f"Rendered 23-letter 3D VSL pose preview to {out}")
