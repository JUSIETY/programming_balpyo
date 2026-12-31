"""DK2 모션(.npz, 관절 19개) -> Isaac Lab humanoid_28 모션(.npz, 자유도 28개) 변환기.

    pip install numpy scipy
    python retarget_dk2.py                 # 전체 변환
    python retarget_dk2.py --only rifle    # 경로에 rifle 이 들어간 것만

결과: TRAIN/motions/walk/... (반복 동작), TRAIN/motions/action/... (1회 동작)
Isaac Sim 이 없는 일반 파이썬에서도 돌아갑니다.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
FPS = 30  # HumanoidAmpEnv 의 제어 주기(1/60초 x decimation 2)와 같음

# ---- humanoid_28 구조 (amp_humanoid.xml 과 같고, Isaac Lab 기본 모션 파일로 대조함) ----
# 이름, 부모, 부모 기준 위치, 관절 이름, 관절 종류(3=3축 회전벡터, 1=y축 힌지, 0=고정)
BODIES = [
    ("pelvis", None, (0, 0, 0), None, 0),
    ("torso", "pelvis", (0, 0, 0.236151), "abdomen", 3),
    ("head", "torso", (0, 0, 0.223894), "neck", 3),
    ("right_upper_arm", "torso", (-0.02405, -0.18311, 0.2435), "right_shoulder", 3),
    ("right_lower_arm", "right_upper_arm", (0, 0, -0.274788), "right_elbow", 1),
    ("right_hand", "right_lower_arm", (0, 0, -0.258947), None, 0),
    ("left_upper_arm", "torso", (-0.02405, 0.18311, 0.2435), "left_shoulder", 3),
    ("left_lower_arm", "left_upper_arm", (0, 0, -0.274788), "left_elbow", 1),
    ("left_hand", "left_lower_arm", (0, 0, -0.258947), None, 0),
    ("right_thigh", "pelvis", (0, -0.084887, 0), "right_hip", 3),
    ("right_shin", "right_thigh", (0, 0, -0.421546), "right_knee", 1),
    ("right_foot", "right_shin", (0, 0, -0.40987), "right_ankle", 3),
    ("left_thigh", "pelvis", (0, 0.084887, 0), "left_hip", 3),
    ("left_shin", "left_thigh", (0, 0, -0.421546), "left_knee", 1),
    ("left_foot", "left_shin", (0, 0, -0.40987), "left_ankle", 3),
]
BODY_NAMES = [b[0] for b in BODIES]
BI = {n: i for i, n in enumerate(BODY_NAMES)}
LIMITS_DEG = {
    "abdomen": [(-60, 60), (-60, 90), (-50, 50)],
    "neck": [(-50, 50), (-40, 60), (-45, 45)],
    "right_shoulder": [(-180, 45), (-180, 60), (-90, 90)],
    "left_shoulder": [(-45, 180), (-180, 60), (-90, 90)],
    "right_elbow": [(-160, 0)],
    "left_elbow": [(-160, 0)],
    "right_hip": [(-60, 15), (-140, 60), (-60, 35)],
    "left_hip": [(-15, 60), (-140, 60), (-35, 60)],
    "right_knee": [(0, 160)],
    "left_knee": [(0, 160)],
    "right_ankle": [(-30, 30), (-55, 55), (-40, 40)],
    "left_ankle": [(-30, 30), (-55, 55), (-40, 40)],
}
DOF_NAMES, LOWER, UPPER, DOF_OF = [], [], [], {}
for _name, _parent, _off, _joint, _kind in BODIES:
    if _joint:
        DOF_OF[_name] = len(DOF_NAMES)
        DOF_NAMES += [_joint + s for s in ("_x", "_y", "_z")] if _kind == 3 else [_joint]
        for lo, hi in LIMITS_DEG[_joint]:
            LOWER.append(np.radians(lo))
            UPPER.append(np.radians(hi))
LOWER, UPPER = np.array(LOWER), np.array(UPPER)
SOLE = np.array([(x, y, -0.05) for x in (-0.0435, 0.1335) for y in (-0.045, 0.045)])  # 발바닥 네 귀퉁이

# DK2 뼈 방향을 맞출 humanoid 뼈: (부모 바디, 자식 바디, DK2 부모 관절, DK2 자식 관절, 가중치)
BONES = []
for s in ("left", "right"):
    BONES += [
        (f"{s}_upper_arm", f"{s}_lower_arm", f"{s}_shoulder", f"{s}_elbow", 1.0),
        (f"{s}_lower_arm", f"{s}_hand", f"{s}_elbow", f"{s}_wrist", 1.0),
        (f"{s}_thigh", f"{s}_shin", f"{s}_hip", f"{s}_knee", 1.5),
        (f"{s}_shin", f"{s}_foot", f"{s}_knee", f"{s}_ankle", 1.5),
    ]
# 회전을 맞출 바디: (humanoid 바디, DK2 관절, 가중치). DK2 는 고관절이 spine 에 붙어 있어 골반에 spine 을 씀
ROTS = [
    ("pelvis", "spine", 1.0),
    ("torso", "chest", 1.0),
    ("head", "head", 0.5),
    ("left_foot", "left_ankle", 0.7),
    ("right_foot", "right_ankle", 0.7),
]


def rotvec_to_mat(v):
    """회전벡터 (...,3) -> 회전행렬 (...,3,3)"""
    t = np.sqrt((v * v).sum(-1))[..., None, None]
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(v.shape[:-1] + (3, 3))
    small = t < 1e-6
    ts = np.where(small, 1.0, t)
    a = np.where(small, 1.0, np.sin(ts) / ts)
    b = np.where(small, 0.5, (1 - np.cos(ts)) / ts**2)
    return np.eye(3) + a * k + b * (k @ k)


def forward_kinematics(root_pos, root_rotvec, dof):
    """배치 순기구학. 반환: 위치 (N,15,3), 회전행렬 (N,15,3,3)"""
    n = len(dof)
    pos, rot = np.zeros((n, 15, 3)), np.zeros((n, 15, 3, 3))
    pos[:, 0], rot[:, 0] = root_pos, rotvec_to_mat(root_rotvec)
    for i, (name, parent, off, _joint, kind) in enumerate(BODIES):
        if parent is None:
            continue
        p = BI[parent]
        pos[:, i] = pos[:, p] + rot[:, p] @ np.array(off, float)
        if kind == 0:
            rot[:, i] = rot[:, p]
            continue
        k = DOF_OF[name]
        v = dof[:, k : k + 3] if kind == 3 else np.stack([0 * dof[:, k], dof[:, k], 0 * dof[:, k]], -1)
        rot[:, i] = rot[:, p] @ rotvec_to_mat(v)
    return pos, rot


def solve_ik(dirs, rots, loop):
    """프레임마다 [골반 회전벡터 3 + 관절 28]을 구합니다. 직전 프레임에서 이어서 풀어 튐을 막습니다."""
    n = len(dirs)
    pi = [BI[b[0]] for b in BONES]
    ci = [BI[b[1]] for b in BONES]
    bw = np.array([b[4] for b in BONES])[:, None]
    ri = [BI[r[0]] for r in ROTS]
    rw = np.array([r[2] for r in ROTS])[:, None, None] * 0.7
    lo = np.concatenate([np.full(3, -2 * np.pi), LOWER])
    hi = np.concatenate([np.full(3, 2 * np.pi), UPPER])
    eps = 1e-5

    def residual(xs, prev, f):
        pos, rot = forward_kinematics(np.zeros((len(xs), 3)), xs[:, :3], xs[:, 3:])
        d = pos[:, ci] - pos[:, pi]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return np.concatenate(
            [
                ((d - dirs[f]) * bw).reshape(len(xs), -1),
                ((rot[:, ri] - rots[f]) * rw).reshape(len(xs), -1),
                (xs - prev) * 0.05,
                xs[:, 3:] * 0.01,
            ],
            1,
        )

    x = np.zeros(31)
    x[:3] = Rotation.from_matrix(rots[0][0]).as_rotvec()
    x = np.clip(x, lo + 1e-4, hi - 1e-4)
    out = np.zeros((n, 31))
    for _ in range(2 if loop else 1):  # 반복 동작은 한 바퀴 더 돌아 처음과 끝을 이음
        for f in range(n):
            prev = x.copy()

            def jac(v):
                # 유한차분 야코비안을 한 번의 배치로 계산
                batch = np.concatenate([v[None] + eps * np.eye(31), v[None] - eps * np.eye(31)])
                r = residual(batch, prev, f)
                return ((r[:31] - r[31:]) / (2 * eps)).T

            nfev = 200 if f == 0 else 40
            sol = least_squares(lambda v: residual(v[None], prev, f)[0], prev, jac, bounds=(lo, hi), max_nfev=nfev)
            out[f] = x = np.clip(sol.x, lo + 1e-4, hi - 1e-4)
    return out


def angular_velocity(rot, dt):
    """월드 기준 각속도 (N,B,3), 중앙 차분"""
    n, b = rot.shape[:2]
    i0, i1 = np.maximum(np.arange(n) - 1, 0), np.minimum(np.arange(n) + 1, n - 1)
    d = rot[i1] @ np.swapaxes(rot[i0], -1, -2)
    w = Rotation.from_matrix(d.reshape(-1, 3, 3)).as_rotvec().reshape(n, b, 3)
    return w / ((i1 - i0) * dt)[:, None, None]


def direction_of(stem):
    if "backward" in stem:
        return np.array([-1.0, 0, 0])
    if "strafe_left" in stem:
        return np.array([0, 1.0, 0])
    if "strafe_right" in stem:
        return np.array([0, -1.0, 0])
    return np.array([1.0, 0, 0])


def convert(src, dst, loop, speed, seconds, hold):
    z = np.load(src, allow_pickle=False)
    names = [str(s) for s in z["joint_names"]]
    j = {s: i for i, s in enumerate(names)}
    if int(z["fps"]) != FPS:
        raise ValueError(f"{src}: {FPS} fps 가 아닙니다")
    pos = z["joint_pos"].astype(float)
    quat = z["joint_rot_global_wxyz"].astype(float)
    rest = z["rest_joint_pos"].astype(float)
    if loop:  # 마지막 프레임 = 첫 프레임
        pos, quat = pos[:-1], quat[:-1]
    n = len(pos)
    rot = Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(n, -1, 3, 3)

    dirs = np.stack([pos[:, j[c]] - pos[:, j[p]] for _, _, p, c, _ in BONES], 1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rots = np.stack([rot[:, j[r[1]]] for r in ROTS], 1)
    x = solve_ik(dirs, rots, loop)
    x = gaussian_filter1d(x, 0.6, axis=0, mode="wrap" if loop else "nearest")
    root_rv, dof = x[:, :3], np.clip(x[:, 3:], LOWER, UPPER)

    # 다리 길이 비율로 이동량을 줄임
    leg = lambda a, b: np.linalg.norm(rest[j[a]] - rest[j[b]])  # noqa: E731
    scale = (0.421546 + 0.40987) / (leg("left_hip", "left_knee") + leg("left_knee", "left_ankle"))
    root = 0.5 * (pos[:, j["left_hip"]] + pos[:, j["right_hip"]]) * scale

    if loop:
        cycles = max(2, int(np.ceil(seconds * FPS / n)))
        vel = direction_of(src.stem) * speed * scale
        root = np.concatenate([root + vel * (c * n / FPS) for c in range(cycles)]) + 0.0
        root += vel * (np.tile(np.arange(n), cycles) / FPS)[:, None]
        root_rv, dof = np.tile(root_rv, (cycles, 1)), np.tile(dof, (cycles, 1))
    elif hold > 0:  # 1회 동작: 끝 자세로 잠시 버티기
        k = int(round(hold * FPS))
        root, root_rv, dof = (np.concatenate([a, np.repeat(a[-1:], k, 0)]) for a in (root, root_rv, dof))

    bp, br = forward_kinematics(root, root_rv, dof)
    # 가장 낮은 발바닥(하위 5% 프레임)을 바닥 z=0 에 맞춤
    sole = np.stack([(bp[:, BI[f], None] + SOLE @ np.swapaxes(br[:, BI[f]], -1, -2))[..., 2] for f in ("left_foot", "right_foot")], 1)
    low = sole.reshape(len(bp), -1).min(1)
    shift = np.percentile(low, 5)
    bp[..., 2] -= shift

    dt = 1 / FPS
    q = Rotation.from_matrix(br.reshape(-1, 3, 3)).as_quat().reshape(len(bp), 15, 4)[..., [3, 0, 1, 2]]
    for f in range(1, len(q)):  # 쿼터니언 부호 연속
        q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    np.savez(
        dst,
        fps=np.int64(FPS),
        dof_names=np.array(DOF_NAMES),
        body_names=np.array(BODY_NAMES),
        dof_positions=f32(dof),
        dof_velocities=f32(np.gradient(dof, dt, axis=0)),
        body_positions=f32(bp),
        body_rotations=f32(q),  # wxyz
        body_linear_velocities=f32(np.gradient(bp, dt, axis=0)),
        body_angular_velocities=f32(angular_velocity(br, dt)),
    )
    # 뼈 방향 오차(도)
    out = np.stack([bp[:n, BI[c]] - bp[:n, BI[p]] for p, c, *_ in BONES], 1)
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    err = np.degrees(np.arccos(np.clip((out * dirs).sum(-1), -1, 1)))
    return len(bp), err.mean(), err.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", type=Path, default=HERE.parent / "DK2_operator_walk_motion")
    ap.add_argument("--action", type=Path, default=HERE.parent / "DK2_operator_action_motion")
    ap.add_argument("--out", type=Path, default=HERE / "motions")
    ap.add_argument("--only", default="", help="상대 경로에 이 글자가 들어간 것만 변환")
    ap.add_argument("--seconds", type=float, default=8.0, help="반복 동작을 이어 붙일 길이(초)")
    ap.add_argument("--hold", type=float, default=0.5, help="1회 동작 끝에서 버티는 시간(초)")
    a = ap.parse_args()

    for kind, src_root in (("walk", a.walk), ("action", a.action)):
        with open(src_root / "index.csv", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            rel = Path(row["file"]).with_suffix(".npz")
            if a.only not in f"{kind}/{rel.as_posix()}":
                continue
            speed = float(row.get("foot_estimated_speed_mps") or 0)
            n, mean, worst = convert(src_root / rel, a.out / kind / rel, kind == "walk", speed, a.seconds, a.hold)
            print(f"{kind}/{rel.as_posix():55s} {n:4d}프레임  뼈 방향 오차 평균 {mean:4.1f}도 / 최대 {worst:5.1f}도", flush=True)


if __name__ == "__main__":
    main()
