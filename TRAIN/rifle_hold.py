"""G1 이 소총을 자연스럽게 드는 팔 자세를 계산합니다. (numpy, scipy)

    python rifle_hold.py        # 결과 확인

게임 캐릭터의 관절 각도를 그대로 옮기면 팔 길이와 손목이 달라서 왼손이 총열덮개까지 가지 않습니다.
그래서 총을 먼저 어깨에 놓고(개머리판은 오른쪽 어깨 앞, 총구는 정면), 두 손이 총의 제자리에 오도록 팔을 풉니다.
G1 은 손목을 굽힐 수 없으므로 팔뚝의 방향이 곧 손의 방향입니다.
"""

from functools import lru_cache

import numpy as np
import retarget_g1 as G
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PALM = {"right": np.array([0.215, 0.030, 0.0]), "left": np.array([0.215, -0.030, 0.0])}  # 팔꿈치 링크에서 본 손바닥
# 총에서 본 위치(x 총구, y 왼쪽, z 위). 원점은 방아쇠 뒤 손잡이 위쪽
GRIP = np.array([0.0, 0.0, -0.035])
GUARD = np.array([0.300, 0.0, -0.030])  # 왼손이 받치는 총열덮개
BUTT = np.array([-0.255, 0.0, 0.010])  # 개머리판 끝
SIDES = ("right", "left")


def arm(side):
    return [i for i, n in enumerate(G.JOINT_NAMES) if n.startswith((f"{side}_shoulder", f"{side}_elbow"))]


ARMS = {side: arm(side) for side in SIDES}


def palms(pos, rv, q):
    """{side: (손바닥 위치, 팔꿈치 링크의 회전)}"""
    b, r = G.forward_kinematics(pos[None], rv[None], q[None])
    out = {}
    for side in SIDES:
        i = G.BI[f"{side}_elbow_roll_link"]
        out[side] = (b[0, i] + r[0, i] @ PALM[side], r[0, i], b[0, G.BI[f"{side}_elbow_pitch_link"]])
    chest = b[0, G.BI["torso_link"]], r[0, G.BI["torso_link"]]
    return out, chest


def solve(pos, rv, q, weights=None):
    """선 자세에서 총을 드는 팔 각도. (q, 총의 위치, 총의 회전)"""
    w = {"grip": 40, "guard": 25, "butt": 14, "palm_r": 1.2, "fist_r": 0.8, "palm_l": 1.2, "point_l": 0.5, "elbow": 1.0, "rest": 0.05}
    w.update(weights or {})
    use = ARMS["right"] + ARMS["left"]
    low, high = G.LOWER[use] + 0.03, G.UPPER[use] - 0.03
    base = q.copy()
    _, chest = palms(pos, rv, q)
    pocket = chest[0] + chest[1] @ np.array([0.10, -0.115, 0.285])  # 오른쪽 어깨 앞, 가슴 바깥
    slant = np.array([0.30, 0.0, 0.95])
    slant /= np.linalg.norm(slant)

    def error(x):
        full = base.copy()
        full[use] = x[:10]
        hands, _ = palms(pos, rv, full)
        gun = x[10:13]
        turn = Rotation.from_euler("ZY", x[13:15]).as_matrix()
        (pr, rr, er), (pl, rl, el) = hands["right"], hands["left"]
        return np.concatenate([
            w["grip"] * (pr - gun - turn @ GRIP),
            w["guard"] * (pl - gun - turn @ GUARD) * [0.5, 1, 1],
            w["butt"] * (gun + turn @ BUTT - pocket),
            w["palm_r"] * (rr[:, 1] - turn[:, 1]),  # 오른손바닥은 왼쪽(총)을 봄
            w["fist_r"] * (rr[:, 2] - turn @ slant),  # 주먹의 축은 손잡이를 따라
            w["palm_l"] * (-rl[:, 1] - turn @ np.array([0.0, -0.35, 0.94])),  # 왼손바닥은 위(총)를 봄
            w["point_l"] * (rl[:, 0] - turn @ np.array([0.85, -0.5, 0.15])),
            w["elbow"] * np.maximum([er[2] - (gun[2] - 0.02), el[2] - (gun[2] - 0.05)], 0) * 5,  # 팔꿈치는 총보다 아래
            40 * x[13:15] * 0.3,  # 총구는 정면
            w["rest"] * (x[:10] - base[use]),
        ])

    best = None
    rng = np.random.default_rng(0)
    for k in range(24):
        start = base[use] + (0 if k == 0 else rng.normal(0, 0.6, 10))
        x0 = np.concatenate([np.clip(start, low, high), pocket - BUTT, [0, 0]])
        r = least_squares(error, x0, bounds=(np.r_[low, [-3] * 3, [-0.3] * 2], np.r_[high, [3] * 3, [0.3] * 2]), max_nfev=300)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    out = base.copy()
    out[use] = x[:10]
    return out, x[10:13], Rotation.from_euler("ZY", x[13:15]).as_matrix(), best.cost


@lru_cache(None)
def _hold(key):
    pos, rv, q = (np.array(v) for v in key)
    return solve(pos, rv, q)


def hold(pos, rv, q):
    return _hold(tuple(tuple(map(float, v)) for v in (pos, rv, q)))


if __name__ == "__main__":
    from pathlib import Path

    m = np.load(Path(__file__).parent / "motions_g1/moves/rifle_aim.npz")
    pos, rv = m["body_pos"][0, 2, 0, 0], Rotation.from_quat(m["body_quat_xyzw"][0, 2, 0, 0]).as_rotvec()
    q, gun, turn, cost = hold(pos, rv, m["joint_pos"][0, 2].mean(0))
    hands, _ = palms(pos, rv, q)
    print("총", gun.round(3), "총구 방향", turn[:, 0].round(2), "오차", round(float(cost), 3))
    print("손잡이에서 오른손까지 %.1f cm" % (100 * np.linalg.norm(hands["right"][0] - gun - turn @ GRIP)))
    print("총열덮개에서 왼손까지 %.1f cm" % (100 * np.linalg.norm(hands["left"][0] - gun - turn @ GUARD)))
    for side in SIDES:
        print(side, {G.JOINT_NAMES[i].replace(side + "_", ""): round(float(q[i]), 2) for i in ARMS[side]})
        print("   손바닥이 보는 쪽", ((1 if side == "right" else -1) * hands[side][1][:, 1]).round(2), "팔뚝 방향", hands[side][1][:, 0].round(2))
