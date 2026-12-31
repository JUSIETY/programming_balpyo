"""행동 모션의 앞뒤에 '선 자세에서 발을 옮겨 시작 자세로', '끝 자세에서 다시 선 자세로' 구간을 붙입니다.

    python make_g1_actions.py      # motions_g1/moves/rifle_actions.npz 생성 (numpy, scipy 필요)

이렇게 하면 모든 행동이 걷기 동작표의 '서 있기'에서 시작하고 끝나서, 걷기와 그대로 이어집니다.
make_g1_moves.py 를 먼저 실행해야 합니다.
"""

import argparse
from pathlib import Path

import numpy as np
import retarget_g1 as G
from rifle_hold import ARMS
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ACTIONS = {  # 이름: 원본 모션
    "kick_left": "action/door_kick/rifle_door_kick_left",
    "kick_right": "action/door_kick/rifle_door_kick_right",
    "open": "action/door_open/rifle_door_open",
    "throw": "action/grenade_throw/grenade_throw_high_right_hand",  # 수류탄, 섬광탄 등 모든 투척이 같은 모션을 씀
    "curtain": "action/curtain/rifle_break_curtain",  # 게임의 break_curtain_rifle
}
# 발은 선 자리에 붙이고 상체로만 하는 행동: 일어나는 순간(원본 30 fps 프레임). 투척은 게임이 정한 손에서 놓는 프레임
IN_PLACE = {"curtain": 18}
TWIST = 0.0  # 발을 붙이고 하는 행동에서는 골반을 돌리지 않음 (발을 붙인 채 골반을 비틀면 넘어짐)
WAIST = 0.6  # 대신 허리를 원본의 이만큼 돌림
SWING = {"kick_right": 1.0, "open": 1.0}  # 총을 든 팔을 원본만큼 움직이는 행동. 이 둘은 팔로 균형을 잡지 않으면 넘어짐
# 문 옆 벽 뒤에서 차기: (차는 구간의 첫 프레임, 끝 프레임, 차는 발 0=왼 1=오른)
# 총을 든 채로 고정할 팔. 나머지 팔은 원본 모션대로 움직임 (투척은 make_throw 가 따로 만듦)
HOLDING = {"kick_left": ("right", "left"), "kick_right": ("right", "left"), "open": ("right",), "curtain": ("right",)}
SIDE_KICKS = {"kick_left": (42, 62, 0), "kick_right": (45, 68, 1)}
STEP_S = 0.8  # 발을 옮기는 시간
HOLD_S = 0.2  # 앞뒤로 가만히 서 있는 시간
SWAY = 0.045  # 발을 들 때 디딘 발 쪽으로 몸을 옮기는 거리(m)
LIFT = 0.05  # 발을 드는 높이(m)
FEET = [G.BI["left_ankle_roll_link"], G.BI["right_ankle_roll_link"]]
LEGS = [i for i, n in enumerate(G.JOINT_NAMES) if "hip" in n or "knee" in n or "ankle" in n]


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def solve_legs(pos, rv, q, want_p, want_r, x):
    """두 발이 원하는 위치와 방향에 오도록 다리 관절각을 풉니다."""
    out = q.copy()
    lo, hi = G.LOWER[LEGS] + 1e-4, G.UPPER[LEGS] - 1e-4
    for f in range(len(q)):
        prev = x

        def residual(v, f=f, prev=prev):
            v = np.atleast_2d(v)
            full = np.repeat(q[f][None], len(v), 0)
            full[:, LEGS] = v
            b, r = G.forward_kinematics(np.repeat(pos[f][None], len(v), 0), np.repeat(rv[f][None], len(v), 0), full)
            return np.concatenate([
                ((b[:, FEET] - want_p[f]) * 20).reshape(len(v), -1),
                (r[:, FEET] - want_r[f]).reshape(len(v), -1),
                (v - prev) * 0.05,
            ], 1)

        def jac(v):
            e = 1e-5 * np.eye(len(LEGS))
            r = residual(np.concatenate([v + e, v - e]))
            return ((r[: len(LEGS)] - r[len(LEGS) :]) / 2e-5).T

        x = least_squares(lambda v: residual(v)[0], np.clip(prev, lo, hi), jac, bounds=(lo, hi), max_nfev=40).x
        out[f, LEGS] = x
    return out


MASS = {  # 링크별 질량(kg)과 무게중심(링크 기준, m). 손가락 무게는 zero_link 에 합침
    "pelvis": (2.860, (0.000, 0.000, -0.076)),
    "torso_link": (7.520, (0.002, 0.002, 0.209)),
}
for _side, _s in (("left", 1), ("right", -1)):
    MASS |= {
        f"{_side}_hip_pitch_link": (1.299, (0.002, 0.049 * _s, -0.001)),
        f"{_side}_hip_roll_link": (1.446, (0.025, -0.001 * _s, -0.086)),
        f"{_side}_hip_yaw_link": (2.052, (-0.054, -0.011 * _s, -0.141)),
        f"{_side}_knee_link": (2.252, (0.006, 0.007 * _s, -0.117)),
        f"{_side}_ankle_pitch_link": (0.074, (-0.007, 0.0, 0.011)),
        f"{_side}_ankle_roll_link": (0.391, (0.025, 0.0, -0.013)),
        f"{_side}_shoulder_pitch_link": (0.713, (-0.001, 0.049 * _s, 0.001)),
        f"{_side}_shoulder_roll_link": (0.642, (-0.003, 0.007 * _s, -0.065)),
        f"{_side}_shoulder_yaw_link": (0.713, (0.0, -0.004 * _s, -0.072)),
        f"{_side}_elbow_pitch_link": (0.601, (0.064, 0.003 * _s, 0.0)),
        f"{_side}_elbow_roll_link": (0.634, (0.157, 0.002 * _s, 0.0)),
        f"{_side}_zero_link": (0.113, (-0.027, -0.036 * _s, 0.0)),
    }
FLAT = 0.031  # 발바닥이 바닥에 붙었을 때 발목 링크 높이(m)


def balance_point(pos, rv, q):
    """프레임마다 온몸의 무게중심 (n, 3)."""
    b, r = G.forward_kinematics(pos, rv, q)
    total = sum(m for m, _ in MASS.values())
    return sum(m * (b[:, G.BI[n]] + r[:, G.BI[n]] @ np.array(c)) for n, (m, c) in MASS.items()) / total


def flat_foot(r):
    """발의 방향에서 좌우로 튼 각도만 남긴 회전."""
    return Rotation.from_euler("Z", np.arctan2(r[1, 0], r[0, 0])).as_matrix()


def keep_balance(pos, rv, q, stand):
    """팔을 뻗을 때 무게중심이 발 밖으로 나가지 않게, 발은 그대로 두고 골반을 뒤로 뺍니다."""
    bp, br = G.forward_kinematics(pos, rv, q)
    feet, turn = bp[:, FEET].copy(), br[:, FEET].copy()
    for k in (0, 1):  # 떠 있는 발은 두고, 땅에 있는 발은 바닥에 평평하게 붙임
        planted = np.clip((0.075 - feet[:, k, 2]) / 0.02, 0, 1)
        feet[:, k, 2] += planted * (FLAT - feet[:, k, 2])
        level = np.stack([flat_foot(r) for r in turn[:, k]])
        turn[planted > 0.5, k] = level[planted > 0.5]
    com = balance_point(pos, rv, q)[:, :2]
    want = com.copy()
    # 앞: 왼발(앞발) 가운데를 넘지 않게
    front = feet[:, 0, 0] + 0.02
    want[:, 0] = np.minimum(want[:, 0], front)
    # 옆: 오른발을 옮기는 동안은 왼발 위로, 그 밖에는 두 발 사이로
    moving = np.abs(np.gradient(feet[:, 1, 0])) > 0.0005
    middle = feet[:, :, 1].mean(1)
    want[:, 1] = np.where(moving, feet[:, 0, 1] - 0.015, np.clip(want[:, 1], middle - 0.01, middle + 0.03))
    kernel = np.hanning(17)
    kernel /= kernel.sum()
    want = np.stack([np.convolve(np.pad(want[:, i], 8, mode="edge"), kernel, mode="valid") for i in (0, 1)], 1)
    want[0] = com[0]
    pos = pos.copy()
    for _ in range(5):
        q = solve_legs(pos, rv, q, feet, turn, stand[2][LEGS])
        pos[:, :2] += want - balance_point(pos, rv, q)[:, :2]
    return pos, rv, solve_legs(pos, rv, q, feet, turn, stand[2][LEGS])


def transition(a, b):
    """자세 a 에서 b 로. 오른발만 들어서 옮기고 왼발은 제자리에 둡니다. 자세 = (골반 위치, 골반 회전, 관절각)."""
    n = int(round(STEP_S * G.FPS))
    u = np.arange(1, n) / n
    s = smooth(u)
    pos = a[0] + s[:, None] * (b[0] - a[0])
    pos[:, 1] += SWAY * np.sin(np.pi * u) ** 2  # +y 가 왼쪽
    rv = Slerp([0, 1], Rotation.from_rotvec(np.stack([a[1], b[1]])))(s).as_rotvec()
    q = a[2] + s[:, None] * (b[2] - a[2])
    ends_p, ends_r = G.forward_kinematics(np.stack([a[0], b[0]]), np.stack([a[1], b[1]]), np.stack([a[2], b[2]]))
    swing = smooth((u - 0.25) / 0.5)  # 가운데 절반 동안만 발이 떠 있음
    want_p, want_r = np.zeros((n - 1, 2, 3)), np.zeros((n - 1, 2, 3, 3))
    for k, f in enumerate(FEET):
        w = swing if k == 1 else s
        want_p[:, k] = ends_p[0, f] + w[:, None] * (ends_p[1, f] - ends_p[0, f])
        want_r[:, k] = Slerp([0, 1], Rotation.from_matrix(ends_r[:, f]))(w).as_matrix()
    want_p[:, 1, 2] += LIFT * np.sin(np.pi * np.clip((u - 0.25) / 0.5, 0, 1)) ** 2
    q = solve_legs(pos, rv, q, want_p, want_r, a[2][LEGS])
    return pos, rv, q


def make_side_kick(stand, pos, rv, q, first, last, foot):
    """문 옆에서 차기. 원본은 디딘 발로 미끄러지며 몸을 돌리고 차지만, 도는 것은 로봇의 제자리 돌기로
    미리 하므로 차는 부분만 씁니다. 디딘 발은 선 자세 그대로 두고, 반대쪽 발만 들어서 찬 뒤 내려놓습니다."""
    held = 1 - foot
    p0, r0 = G.forward_kinematics(*(v[None] for v in stand))
    home = [p0[0, f] for f in FEET]
    flat0 = [flat_foot(r0[0, f]) for f in FEET]
    # 디딘 발이 선 자세의 그 발과 겹치도록 원본 전체를 돌리고 옮김
    bp, br = G.forward_kinematics(pos, rv, q)
    mid = (first + last) // 2
    now = flat_foot(br[mid, FEET[held]])
    turn = Rotation.from_matrix(flat0[held] @ now.T)
    pivot = np.array([*bp[first:last, FEET[held], :2].mean(0), 0.0])
    base = np.array([*home[held][:2], 0.0])
    pos = turn.apply(pos - pivot) + base
    rv = (turn * Rotation.from_rotvec(rv)).as_rotvec()
    bp, br = G.forward_kinematics(pos, rv, q)
    com = balance_point(pos, rv, q)[:, :2]
    com0 = balance_point(*(v[None] for v in stand))[0, :2]
    center = home[held][:2] + np.array([0.03, 0.0])
    kick_com = com[first:last] + 0.95 * (center - com[first:last])

    def body(f):
        return pos[f, 2] - 0.02, rv[f], q[f]

    def mix(a, b, w):
        rot = Slerp([0, 1], Rotation.from_rotvec(np.stack([a[1], b[1]])))(w).as_rotvec()
        return a[0] + w * (b[0] - a[0]), rot, a[2] + w * (b[2] - a[2])

    s0 = (stand[0][2], stand[1], stand[2])
    lift = (bp[first, FEET[foot]], br[first, FEET[foot]])
    drop = (home[foot], flat0[foot])
    after = (bp[last, FEET[foot]], br[last, FEET[foot]])
    # (시간, 시작 자세, 끝 자세, 끝날 때 무게중심, 발 시작, 발 끝)
    phases = [
        (0.50, s0, mix(s0, body(first), 0.25), 0.15 * com0 + 0.85 * center, drop, drop),
        (0.50, mix(s0, body(first), 0.25), body(first), kick_com[0], drop, lift),
        None,
        (0.55, body(last), mix(body(last), s0, 0.75), 0.15 * com0 + 0.85 * center, after, drop),
        (0.55, mix(body(last), s0, 0.75), s0, com0, drop, drop),
    ]
    Z, RV, JQ, FP, FR, knots, t, marks = [], [], [], [], [], [(0.0, com0)], 0.0, None
    for phase in phases:
        if phase is None:
            marks = [len(Z), len(Z) + last - first]
            for i, f in enumerate(range(first + 1, last + 1)):
                z, r, j = body(f)
                Z.append(z), RV.append(r), JQ.append(j)
                FP.append(bp[f, FEET[foot]]), FR.append(br[f, FEET[foot]])
                t += 1 / G.FPS
                if i % 5 == 4 and i < last - first - 3:
                    knots.append((t, kick_com[i]))
            knots.append((t, kick_com[-1]))
            continue
        seconds, a, b, c, foot_a, foot_b = phase
        n = int(round(seconds * G.FPS))
        for u in np.arange(1, n + 1) / n:
            w = smooth(u)
            z, r, j = mix(a, b, w)
            Z.append(z), RV.append(r), JQ.append(j)
            FP.append(foot_a[0] + w * (foot_b[0] - foot_a[0]))
            FR.append(Slerp([0, 1], Rotation.from_matrix(np.stack([foot_a[1], foot_b[1]])))(w).as_matrix())
        t += n / G.FPS
        knots.append((t, c))
    from scipy.interpolate import CubicSpline

    curve = CubicSpline([k[0] for k in knots], np.stack([k[1] for k in knots]), bc_type="clamped")
    want = curve(np.arange(1, len(Z) + 1) / G.FPS)
    P = np.concatenate([want - (com0 - stand[0][:2]), np.array(Z)[:, None]], 1)
    feet, turned = np.zeros((len(Z), 2, 3)), np.zeros((len(Z), 2, 3, 3))
    feet[:, held], turned[:, held] = home[held], flat0[held]
    feet[:, foot], turned[:, foot] = np.array(FP), np.array(FR)
    RV, JQ = np.array(RV), np.array(JQ)
    for _ in range(6):
        JQ = solve_legs(P, RV, JQ, feet, turned, stand[2][LEGS])
        P[:, :2] += want - balance_point(P, RV, JQ)[:, :2]
    JQ = solve_legs(P, RV, JQ, feet, turned, stand[2][LEGS])
    error = np.linalg.norm(G.forward_kinematics(P, RV, JQ)[0][:, FEET] - feet, axis=-1)
    print(f"   발 위치 오차: 디딘 발 최대 {error[:, held].max() * 100:.1f}, 차는 발 최대 {error[:, foot].max() * 100:.1f} cm")
    return P, RV, JQ, marks


def make_in_place(stand, rv, q):
    """발과 무게중심은 선 자세 그대로 두고 상체 동작만 가져옵니다."""
    p0, r0 = G.forward_kinematics(*(v[None] for v in stand))
    n, blend = len(q), int(round(0.5 * G.FPS))
    u = np.arange(1, blend + 1) / blend
    base = Rotation.from_rotvec(stand[1])
    turn = (base.inv() * Rotation.from_rotvec(rv)).as_rotvec() * TWIST
    # 앞뒤로 선 자세에서 이어지게 함
    weight = np.concatenate([smooth(u), np.ones(n), smooth(1 - u)])
    index = np.concatenate([np.zeros(blend, int), np.arange(n), np.full(blend, n - 1)])
    rv = (base * Rotation.from_rotvec(turn[index] * weight[:, None])).as_rotvec()
    q = stand[2] + weight[:, None] * (q[index] - stand[2])
    pos = np.repeat(stand[0][None], len(q), 0)
    feet, turned = np.repeat(p0[:, FEET], len(q), 0), np.repeat(r0[:, FEET], len(q), 0)
    com0 = balance_point(*(v[None] for v in stand))[0, :2]
    q[:, LEGS] = stand[2][LEGS]
    waist = G.JI["torso_joint"]
    q[:, waist] = stand[2][waist] + WAIST * (q[:, waist] - stand[2][waist])
    for _ in range(6):
        q = solve_legs(pos, rv, q, feet, turned, stand[2][LEGS])
        pos[:, :2] += com0 - balance_point(pos, rv, q)[:, :2]
    return pos, rv, solve_legs(pos, rv, q, feet, turned, stand[2][LEGS]), blend


def make_throw(stand):
    """머리 위로 던지기. 원본의 오른손과 팔꿈치 궤적을 G1 의 팔 길이로 줄여 따라가게 합니다.

    발과 골반은 선 자세 그대로, 왼팔은 소총을 든 자세 그대로 둡니다. 각도를 그대로 옮기면(다른 동작의 방식)
    팔 길이와 관절 범위가 달라 손이 머리 위로 올라가지 않고 옆으로 휩쓸고 지나갔습니다.
    돌려주는 값: (골반 위치, 방향, 관절), 손에서 놓는 프레임
    """
    z = np.load(HERE / "motions_g1" / "action" / "grenade_throw" / "right_hand_path.npz")
    p0, r0 = G.forward_kinematics(*(v[None] for v in stand))
    chest = (p0[0, G.BI["left_shoulder_pitch_link"]] + p0[0, G.BI["right_shoulder_pitch_link"]]) / 2
    end, elbow = G.BI["right_elbow_roll_link"], G.BI["right_elbow_pitch_link"]
    tip = np.array([0.2, 0, 0])
    hand0 = p0[0, end] + r0[0, end] @ tip
    # 원본 프레임 -> 시각(초). 뒤로 당기기는 천천히, 뿌리는 순간은 원본에 가깝게
    keys = {24: 0.75, 28: 0.95, 32: 1.15, 34: 1.33, 35: 1.45, 36: 1.57, 38: 1.76, 40: 1.95}
    release, finish = keys[35], 2.8
    size = 0.40 / 0.54  # 팔 길이의 비
    z = dict(z)
    # 30 fps 원본에서 뿌리는 순간은 두 장 사이라 직선으로 이으면 어깨 옆을 지남. 가운데 점을 머리 위쪽 호로 올림
    z["hand"][35], z["elbow"][35] = (0.12, -0.42, 0.44), (0.06, -0.38, 0.16)
    t = np.array([0.0, *keys.values(), finish])
    path = np.array([hand0, *(chest + size * z["hand"][i] for i in keys), hand0])
    bend = np.array([p0[0, elbow], *(chest + size * z["elbow"][i] for i in keys), p0[0, elbow]])
    clock = np.arange(0, finish + 1e-6, 1 / G.FPS)
    path, bend = (PchipInterpolator(t, v)(clock) for v in (path, bend))
    use = [G.JI["torso_joint"], *(i for i, n in enumerate(G.JOINT_NAMES) if n.startswith(("right_shoulder", "right_elbow")))]
    pos, rv, q = (np.repeat(v[None], len(clock), 0) for v in stand)
    x, low, high = stand[2][use].copy(), G.LOWER[use] + 0.02, G.UPPER[use] - 0.02
    low[0], high[0] = -0.45, 0.45  # 허리는 25도까지만 돌림
    for i in range(len(clock)):

        def error(v, i=i):
            full = q[i].copy()
            full[use] = v
            bp, br = G.forward_kinematics(pos[i : i + 1], rv[i : i + 1], full[None])
            hand = bp[0, end] + br[0, end] @ tip
            return np.concatenate([
                4 * (hand - path[i]), 1.2 * (bp[0, elbow] - bend[i]), 0.12 * (v - x), 0.03 * (v - stand[2][use]), [0.1 * v[0]],
            ])  # fmt: skip

        x = least_squares(error, np.clip(x, low, high), bounds=(low, high), max_nfev=40).x
        q[i, use] = x
    q = gaussian_filter1d(q, 1.5, axis=0, mode="nearest")
    # 처음과 끝은 선 자세로 이어지게
    w = np.minimum(smooth(np.clip(clock / 0.3, 0, 1)), smooth(np.clip((finish - clock) / 0.3, 0, 1)))[:, None]
    q = stand[2] + w * (q - stand[2])
    p1, r1 = np.repeat(p0[:, FEET], len(q), 0), np.repeat(r0[:, FEET], len(q), 0)
    com0 = balance_point(*(v[None] for v in stand))[0, :2]
    for _ in range(6):  # 팔을 휘두르는 만큼 골반을 옮겨 무게중심을 지킴
        q = solve_legs(pos, rv, q, p1, r1, stand[2][LEGS])
        pos[:, :2] += com0 - balance_point(pos, rv, q)[:, :2]
    return pos, rv, solve_legs(pos, rv, q, p1, r1, stand[2][LEGS]), int(round(release * G.FPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", default="moves/rifle_aim")
    ap.add_argument("--out", default="moves/rifle_actions")
    a = ap.parse_args()
    root, dt = HERE / "motions_g1", 1.0 / G.FPS
    m = np.load(root / f"{a.moves}.npz", allow_pickle=False)
    j0 = int(np.abs(m["turns"]).argmin())
    pel = list(m["body_names"]).index("pelvis")
    stand = (
        m["body_pos"][0, j0, 0, pel].astype(float),
        Rotation.from_quat(m["body_quat_xyzw"][0, j0, 0, pel]).as_rotvec(),
        m["joint_pos"][0, j0, 0].astype(float),
    )
    foot0 = G.forward_kinematics(stand[0][None], stand[1][None], stand[2][None])[0][0, FEET[0]]
    k = [G.BI[n] for n in G.TRACKED]
    # 게임 캐릭터가 서서 총을 든 팔 각도
    game_arms = np.load(root / "walk/rifle/walk_forward_aim.npz")["joint_pos"].astype(float).mean(0)
    data = {}
    for name, motion in ACTIONS.items():
        z = np.load(root / f"{motion}.npz", allow_pickle=False)
        pos = z["body_pos_w"][:, 0].astype(float)
        rv = Rotation.from_quat(z["body_quat_w_xyzw"][:, 0]).as_rotvec()
        q = z["joint_pos"].astype(float)
        for side in HOLDING.get(name, ()):  # 총을 든 자세에, 원본에서 균형을 잡느라 움직인 만큼만 더함
            q[:, ARMS[side]] = stand[2][ARMS[side]] + SWING.get(name, 0.0) * (q[:, ARMS[side]] - game_arms[ARMS[side]])
        left = G.forward_kinematics(pos, rv, q)[0][:, FEET[0]]
        # 왼발이 선 자세의 왼발과 같은 자리에서 시작하도록 전체를 옮김
        pos[:, :2] += foot0[:2] - left[0, :2]
        hold = int(round(HOLD_S * G.FPS))

        def still(p):
            return tuple(np.repeat(v[None], hold, 0) for v in p)

        if name in SIDE_KICKS:
            *middle, marks = make_side_kick(stand, pos, rv, q, *SIDE_KICKS[name])
            parts = [still(stand), tuple(middle), still(stand)]
            window = (hold + marks[0], hold + marks[1])
        elif name == "throw":
            *middle, mark = make_throw(stand)
            parts = [still(stand), tuple(middle), still(stand)]
            window = (hold, hold + len(middle[0]))
        elif name in IN_PLACE:
            tail = int(round(0.5 * G.FPS))  # 변환할 때 붙은 끝의 멈춤 구간은 뺌
            *middle, blend = make_in_place(stand, rv[:-tail], q[:-tail])
            parts = [still(stand), tuple(middle), still(stand)]
            window = (hold + blend, hold + blend + len(q) - tail)
        else:
            into = transition(stand, (pos[0], rv[0], q[0]))
            back = transition((pos[-1], rv[-1], q[-1]), stand)
            parts = [still(stand), into, (pos, rv, q), back, still(stand)]
            window = (hold + len(into[0]), hold + len(into[0]) + len(pos))
        pos, rv, q = (np.concatenate([p[i] for p in parts]) for i in range(3))
        if name == "open":
            pos, rv, q = keep_balance(pos, rv, q, stand)
        # 이어 붙인 자리의 속도를 부드럽게
        kernel = np.array([1, 4, 6, 4, 1]) / 16

        def soften(x):
            pad = np.concatenate([x[:1]] * 2 + [x] + [x[-1:]] * 2)
            return sum(w * pad[i : i + len(x)] for i, w in enumerate(kernel))

        pos, q = soften(pos), soften(q)
        rot = Rotation.from_rotvec(rv).as_quat()
        for i in range(1, len(rot)):
            if rot[i] @ rot[i - 1] < 0:
                rot[i] *= -1
        rv = Rotation.from_quat(soften(rot)).as_rotvec()
        q = np.clip(q, G.LOWER, G.UPPER)
        bp, br = G.forward_kinematics(pos, rv, q)
        quat = Rotation.from_matrix(br[:, k].reshape(-1, 3, 3)).as_quat().reshape(len(q), len(k), 4)
        # 문에 닿는 부분: 차기는 차는 발의 발바닥 가운데, 열기는 왼팔 끝
        if name == "open":
            point = bp[:, G.BI["left_elbow_roll_link"]] + br[:, G.BI["left_elbow_roll_link"]] @ np.array([0.2, 0, 0])
        elif name in IN_PLACE or name == "throw":
            point = bp[:, G.BI["right_elbow_roll_link"]] + br[:, G.BI["right_elbow_roll_link"]] @ np.array([0.2, 0, 0])
        else:
            foot = SIDE_KICKS[name][2]
            point = bp[:, FEET[foot]] + br[:, FEET[foot]] @ np.array([0.04, 0, -0.03])
        # 문이 움직이기 시작할 순간: 그 부분이 가장 멀리 나간 때
        far = np.linalg.norm(point[:, :2], axis=1)
        contact = window[0] + int(np.argmax(far[window[0] : window[1]]))
        if name == "throw":
            contact = hold + mark
        if name in IN_PLACE:
            contact = window[0] + int(round(IN_PLACE[name] / 30 * G.FPS))
        data.update({
            f"{name}_joint_pos": q, f"{name}_joint_vel": np.gradient(q, dt, axis=0),
            f"{name}_body_pos": bp[:, k], f"{name}_body_quat": quat,
            f"{name}_body_lin": np.gradient(bp, dt, axis=0)[:, k],
            f"{name}_body_ang": G.angular_velocity(br, dt)[:, k],
        })
        data[f"{name}_contact"] = np.array([contact, *point[contact]])  # 프레임, 닿는 곳(선 자리 기준 앞, 왼쪽, 위)
        speed = np.abs(np.gradient(q, dt, axis=0)).max()
        print(f"{name}: {len(q) * dt:.2f}초, 닿는 순간 {contact * dt:.2f}초 (앞 {point[contact, 0]:.2f}, 왼쪽 {point[contact, 1]:.2f}, 높이 {point[contact, 2]:.2f} m), 관절 속도 최대 {speed:.0f} rad/s")
    data = {n: v.astype(np.float32) for n, v in data.items()}
    np.savez(root / f"{a.out}.npz", actions=np.array(list(ACTIONS)), fps=np.int64(G.FPS), **data)
    print("저장:", root / f"{a.out}.npz")


if __name__ == "__main__":
    main()
