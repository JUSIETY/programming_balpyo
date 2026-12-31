"""걷기 모션 하나에서 '느리게 걷기, 멈추기, 제자리 돌기' 기준 동작표를 만듭니다.

    python make_g1_moves.py        # motions_g1/moves/rifle_aim.npz 생성 (numpy, scipy 필요)
    python make_g1_moves.py --slow_step 0.35 --out moves/rifle_aim_long     # 보폭을 키운 표 (train_g1_night.py 용)

DK2 에는 이런 동작이 없습니다. 걷기 모션의 발이 땅에 닿아 있는 동안 얼마나 뒤로 밀리는지를 재고,
같은 시간 동안 원하는 속도와 회전만큼 밀리도록 발 위치를 다시 계산한 뒤 다리 관절각을 풉니다.
상체는 조준 자세를 그대로 씁니다.
"""

import argparse
from pathlib import Path

import numpy as np
import retarget_g1 as G
from rifle_hold import ARMS, hold
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SPEEDS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])  # 원래 걷기 속도에 대한 비율
TURNS = np.radians([-90.0, -45.0, 0.0, 45.0, 90.0])  # rad/s
PHASES = 50  # 한 걸음 주기를 나눈 수
COM_X = 0.075  # 서 있을 때 발목의 앞뒤 위치(m). G1 은 발목 힘이 약해서 무게중심이 발목 바로 위(살짝 앞)에 와야 섬
COM_Y = -0.026  # 같은 이유로 두 발을 옆으로 옮기는 거리(m). 총을 든 자세라 무게가 오른쪽으로 쏠려 있음 (--game_arms 일 때는 -0.019)


def one_cycle(joints):
    """모션에서 정확히 반복되는 한 주기(프레임 수)를 찾습니다."""
    b, last = 2, len(joints) - 3
    n = np.arange(20, last - b)
    err = np.abs(joints[b + n] - joints[b]).max(1) + np.abs(joints[b + n + 1] - joints[b + 1]).max(1)
    loop = int(n[np.flatnonzero(err < err.min() + 0.01)[0]])
    cs = CubicSpline(np.arange(len(joints)), joints)
    t = b + np.linspace(0, loop, 200)
    for k in range(8, 0, -1):  # 그 안에 같은 걸음이 여러 번 들어 있으면 더 잘게 나눔
        p = loop / k
        if p >= 15 and np.abs(cs(b + (t - b + p) % loop) - cs(t)).max() < 0.05:
            return b, p
    return b, float(loop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default="walk/rifle/walk_forward_aim")
    ap.add_argument("--out", default="moves/rifle_aim")
    ap.add_argument("--slow_step", type=float, default=0.8, help="느리게 걸을 때 걸음의 빠르기. 작을수록 보폭이 커짐")
    ap.add_argument("--game_arms", action="store_true", help="게임 캐릭터의 팔 각도를 그대로 씀 (예전 방식)")
    a = ap.parse_args()
    root = HERE / "motions_g1"
    z = np.load(root / f"{a.motion}.npz", allow_pickle=False)
    joints = z["joint_pos"].astype(float)
    pel, quat = z["body_pos_w"][:, 0].astype(float), z["body_quat_w_xyzw"][:, 0].astype(float)
    begin, period = one_cycle(joints)
    cycle_s = period / G.FPS
    v0 = (pel[-1, 0] - pel[0, 0]) / ((len(pel) - 1) / G.FPS)
    frames = begin + np.arange(PHASES) / PHASES * period
    t = np.arange(len(joints))
    q0 = CubicSpline(t, joints)(frames)
    pos0 = CubicSpline(t, pel)(frames)
    pos0[:, 0] -= v0 * frames / G.FPS
    pos0[:, :2] -= pos0[:, :2].mean(0)
    rv0 = CubicSpline(t, Rotation.from_quat(quat).as_rotvec())(frames)
    if not a.game_arms:  # 팔은 G1 의 몸에 맞게 총을 든 자세로 고정. 총이 몸통에 붙어 있어 상체도 덜 흔들림
        arms = ARMS["right"] + ARMS["left"]
        q0[:, arms] = hold(np.r_[0, 0, pos0[:, 2].mean()], rv0.mean(0), q0.mean(0))[0][arms]
    bp, br = G.forward_kinematics(pos0, rv0, q0)
    feet = [G.BI["left_ankle_roll_link"], G.BI["right_ankle_roll_link"]]
    legs = [i for i, n in enumerate(G.JOINT_NAMES) if "hip" in n or "knee" in n or "ankle" in n]

    # 발마다: 중심, '땅을 뒤로 민 시간' tau, 들어올린 높이
    foot = []
    for f in feet:
        p, r = bp[:, f], br[:, f]
        x_mid = 0.5 * (p[:, 0].max() + p[:, 0].min())
        ypr = Rotation.from_matrix(r).as_euler("ZYX")
        foot.append({
            "tau": -(p[:, 0] - x_mid) / v0, "x": x_mid, "y": p[:, 1].mean(), "dy": p[:, 1] - p[:, 1].mean(),
            "z0": p[:, 2].min(), "lift": p[:, 2] - p[:, 2].min(), "yaw": ypr[:, 0].mean(), "pitch": ypr[:, 1],
        })
    flat = 0.031  # 발바닥이 평평할 때 발목 링크 높이
    q_mean, rv_mean, z_mean = q0.mean(0), rv0.mean(0), pos0[:, 2].mean()
    stand_shift = COM_X - 0.5 * (foot[0]["x"] + foot[1]["x"])

    shape = (len(SPEEDS), len(TURNS), PHASES)
    J = np.zeros(shape + (G.NJ,))
    P = np.zeros(shape + (len(G.TRACKED), 3))
    Q = np.zeros(shape + (len(G.TRACKED), 4))
    freq = np.zeros(shape[:2])
    track = [G.BI[n] for n in G.TRACKED]
    worst = 0.0
    for i, s in enumerate(SPEEDS):
        for j, w in enumerate(TURNS):
            moving = s > 0 or w != 0
            freq[i, j] = a.slow_step + (1 - a.slow_step) * s if s > 0 else 0.8
            lift_gain = max(0.6, s) if moving else 0.0
            q = q_mean + s * (q0 - q_mean)
            rv = rv_mean + s * (rv0 - rv_mean)
            sway = max(1.0, s) if moving else 0.0  # 발을 들려면 천천히 움직일 때도 몸을 디딘 발 쪽으로 옮겨야 함
            pp = pos0 * [s, sway, s] + np.array([0, 0, (1 - s) * z_mean])
            want_p, want_r = np.zeros((PHASES, 2, 3)), np.zeros((PHASES, 2, 3, 3))
            for k, d in enumerate(foot):
                tau = d["tau"] / freq[i, j]
                cx = d["x"] + (1 - s) * stand_shift
                x, y = cx - s * v0 * tau, d["y"] + (1 - s) * COM_Y + s * d["dy"]
                yaw = -w * tau
                c, n = np.cos(yaw), np.sin(yaw)
                want_p[:, k, 0], want_p[:, k, 1] = c * x - n * y, n * x + c * y
                want_p[:, k, 2] = s * d["z0"] + (1 - s) * flat + lift_gain * d["lift"]
                want_r[:, k] = Rotation.from_euler(
                    "ZYX", np.stack([yaw + d["yaw"], s * d["pitch"], 0 * yaw], 1)
                ).as_matrix()

            x = q[0, legs]
            for rounds in range(2):  # 두 바퀴 돌아 처음과 끝을 이음
                for f in range(PHASES):
                    base, prev = q[f].copy(), x

                    def residual(v, f=f, base=base, prev=prev):
                        v = np.atleast_2d(v)
                        full = np.repeat(base[None], len(v), 0)
                        full[:, legs] = v
                        b, r = G.forward_kinematics(np.repeat(pp[f][None], len(v), 0), np.repeat(rv[f][None], len(v), 0), full)
                        return np.concatenate([
                            ((b[:, feet] - want_p[f]) * 20).reshape(len(v), -1),
                            ((r[:, feet] - want_r[f]) * 1.0).reshape(len(v), -1),
                            (v - prev) * 0.05,
                        ], 1)

                    def jac(v):
                        e = 1e-5 * np.eye(len(legs))
                        r = residual(np.concatenate([v + e, v - e]))
                        return ((r[: len(legs)] - r[len(legs) :]) / 2e-5).T

                    lo, hi = G.LOWER[legs], G.UPPER[legs]
                    x = least_squares(lambda v: residual(v)[0], np.clip(prev, lo + 1e-4, hi - 1e-4), jac, bounds=(lo, hi), max_nfev=40).x
                    q[f, legs] = x
            b, r = G.forward_kinematics(pp, rv, q)
            worst = max(worst, np.linalg.norm(b[:, feet] - want_p, axis=-1).max())
            J[i, j], P[i, j] = q, b[:, track]
            Q[i, j] = Rotation.from_matrix(r[:, track].reshape(-1, 3, 3)).as_quat().reshape(PHASES, -1, 4)
    Q *= np.where((Q * Q[:1, :1, :1]).sum(-1, keepdims=True) < 0, -1, 1)
    out = root / f"{a.out}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, joint_names=np.array(G.JOINT_NAMES), body_names=np.array(G.TRACKED), speeds=SPEEDS * v0, turns=TURNS,
        cycle_s=cycle_s, freq=freq.astype(np.float32), joint_pos=J.astype(np.float32),
        body_pos=P.astype(np.float32), body_quat_xyzw=Q.astype(np.float32),
        phase_scale=np.array([begin / (len(joints) - 1), period / (len(joints) - 1)]),
    )
    print(f"한 주기 {cycle_s:.3f}초, 최고 속도 {v0:.2f} m/s, 발 위치 오차 최대 {worst * 100:.1f} cm -> {out}")


if __name__ == "__main__":
    main()
