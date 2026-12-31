"""DK2 모션(.npz, 관절 19개) -> Unitree G1(Isaac Lab g1_minimal, 몸 관절 23개) 모션 변환기.

    pip install numpy scipy
    python retarget_g1.py                 # 전체 변환
    python retarget_g1.py --only rifle    # 경로에 rifle 이 들어간 것만

결과: TRAIN/motions_g1/walk/..., TRAIN/motions_g1/action/...
Isaac Sim 이 없는 일반 파이썬에서도 돌아갑니다. 회전값은 Isaac Lab 3.x 와 같은 xyzw 순서로 저장합니다.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from retarget_dk2 import FPS as SRC_FPS
from retarget_dk2 import angular_velocity, direction_of, rotvec_to_mat
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
FPS = 50  # g1_env.py 의 제어 주기(0.005초 x 4)와 같아야 함

# G1 구조. 이름, 부모, 부모 기준 위치, 부모 기준 회전(wxyz), 관절, 축, 최소각, 최대각(rad)
BODIES = [
    ("pelvis", None, (0, 0, 0), (1, 0, 0, 0), None, None, 0, 0),
    ("left_hip_pitch_link", "pelvis", (0, 0.06445, -0.1027), (0.984807, 0, -0.17365, 0), "left_hip_pitch_joint", "y", -2.35, 3.05),
    ("left_hip_roll_link", "left_hip_pitch_link", (0, 0.0523, 0), (1, 0, 0, 0), "left_hip_roll_joint", "x", -0.26, 2.53),
    ("left_hip_yaw_link", "left_hip_roll_link", (0.01966, -0.0012139, -0.1241), (1, 0, 0, 0), "left_hip_yaw_joint", "z", -2.75, 2.75),
    ("left_knee_link", "left_hip_yaw_link", (-0.078292, -0.0017335, -0.177225), (0.967714, 0, 0.252052, 0), "left_knee_joint", "y", -0.33489, 2.5449),
    ("left_ankle_pitch_link", "left_knee_link", (0, 0.0040687, -0.30007), (0.99678, 0, -0.0801788, 0), "left_ankle_pitch_joint", "y", -0.68, 0.73),
    ("left_ankle_roll_link", "left_ankle_pitch_link", (0, 0, -0.017558), (1, 0, 0, 0), "left_ankle_roll_joint", "x", -0.2618, 0.2618),
    ("right_hip_pitch_link", "pelvis", (0, -0.06445, -0.1027), (0.984807, 0, -0.17365, 0), "right_hip_pitch_joint", "y", -2.35, 3.05),
    ("right_hip_roll_link", "right_hip_pitch_link", (0, -0.0523, 0), (1, 0, 0, 0), "right_hip_roll_joint", "x", -2.53, 0.26),
    ("right_hip_yaw_link", "right_hip_roll_link", (0.01966, 0.0012139, -0.1241), (1, 0, 0, 0), "right_hip_yaw_joint", "z", -2.75, 2.75),
    ("right_knee_link", "right_hip_yaw_link", (-0.078292, 0.0017335, -0.177225), (0.967714, 0, 0.252052, 0), "right_knee_joint", "y", -0.33489, 2.5449),
    ("right_ankle_pitch_link", "right_knee_link", (0, -0.0040687, -0.30007), (0.99678, 0, -0.0801788, 0), "right_ankle_pitch_joint", "y", -0.68, 0.73),
    ("right_ankle_roll_link", "right_ankle_pitch_link", (0, 0, -0.017558), (1, 0, 0, 0), "right_ankle_roll_joint", "x", -0.2618, 0.2618),
    ("torso_link", "pelvis", (0, 0, 0), (1, 0, 0, 0), "torso_joint", "z", -2.618, 2.618),
    ("left_shoulder_pitch_link", "torso_link", (-0.0025, 0.10396, 0.25928), (0.990268, 0.139172, 0, 0), "left_shoulder_pitch_joint", "y", -2.9671, 2.7925),
    ("left_shoulder_roll_link", "left_shoulder_pitch_link", (0, 0.052, 0), (0.990268, -0.139172, 0, 0), "left_shoulder_roll_joint", "x", -1.5882, 2.2515),
    ("left_shoulder_yaw_link", "left_shoulder_roll_link", (-0.00354, 0.0062424, -0.1032), (1, 0, 0, 0), "left_shoulder_yaw_joint", "z", -2.618, 2.618),
    ("left_elbow_pitch_link", "left_shoulder_yaw_link", (0, 0.00189, -0.0855), (1, 0, 0, 0), "left_elbow_pitch_joint", "y", -0.2268, 3.4208),
    ("left_elbow_roll_link", "left_elbow_pitch_link", (0.1, 0, 0), (1, 0, 0, 0), "left_elbow_roll_joint", "x", -2.0943, 2.0943),
    ("left_zero_link", "left_elbow_roll_link", (0.17, 0, 0), (1, 0, 0, 0), None, None, 0, 0),
    ("right_shoulder_pitch_link", "torso_link", (-0.0025, -0.10396, 0.25928), (0.990268, -0.139172, 0, 0), "right_shoulder_pitch_joint", "y", -2.9671, 2.7925),
    ("right_shoulder_roll_link", "right_shoulder_pitch_link", (0, -0.052, 0), (0.990268, 0.139172, 0, 0), "right_shoulder_roll_joint", "x", -2.2515, 1.5882),
    ("right_shoulder_yaw_link", "right_shoulder_roll_link", (-0.00354, -0.0062424, -0.1032), (1, 0, 0, 0), "right_shoulder_yaw_joint", "z", -2.618, 2.618),
    ("right_elbow_pitch_link", "right_shoulder_yaw_link", (0, -0.00189, -0.0855), (1, 0, 0, 0), "right_elbow_pitch_joint", "y", -0.2268, 3.4208),
    ("right_elbow_roll_link", "right_elbow_pitch_link", (0.1, 0, 0), (1, 0, 0, 0), "right_elbow_roll_joint", "x", -2.0943, 2.0943),
    ("right_zero_link", "right_elbow_roll_link", (0.17, 0, 0), (1, 0, 0, 0), None, None, 0, 0),
]
BODY_NAMES = [b[0] for b in BODIES]
BI = {n: i for i, n in enumerate(BODY_NAMES)}
JOINT_NAMES = [b[4] for b in BODIES if b[4]]
JI = {n: i for i, n in enumerate(JOINT_NAMES)}
NJ = len(JOINT_NAMES)
LOWER = np.array([b[6] for b in BODIES if b[4]])
UPPER = np.array([b[7] for b in BODIES if b[4]])
# 관절 한계의 95% 까지만 사용
_mid, _half = 0.5 * (LOWER + UPPER), 0.5 * (UPPER - LOWER) * 0.95
LOWER, UPPER = _mid - _half, _mid + _half
_OFF_ROT = [Rotation.from_quat(np.array(b[3])[[1, 2, 3, 0]]).as_matrix() for b in BODIES]
_AXIS = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}
SOLE = np.array([(x, y, -0.03) for x in (-0.06, 0.13) for y in (-0.02, 0.02)])  # 발바닥 네 귀퉁이

# 학습 때 추적할 링크
TRACKED = [
    "pelvis",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_pitch_link",
    "right_elbow_pitch_link",
    "left_elbow_roll_link",
    "right_elbow_roll_link",
]

# DK2 뼈 방향을 맞출 G1 링크: (부모, 자식, DK2 부모 관절, DK2 자식 관절, 가중치)
BONES = []
for _s in ("left", "right"):
    BONES += [
        (f"{_s}_shoulder_roll_link", f"{_s}_elbow_pitch_link", f"{_s}_shoulder", f"{_s}_elbow", 1.0),
        (f"{_s}_elbow_pitch_link", f"{_s}_zero_link", f"{_s}_elbow", f"{_s}_wrist", 1.0),
        (f"{_s}_hip_roll_link", f"{_s}_knee_link", f"{_s}_hip", f"{_s}_knee", 1.5),
        (f"{_s}_knee_link", f"{_s}_ankle_pitch_link", f"{_s}_knee", f"{_s}_ankle", 1.5),
    ]
# 회전을 맞출 링크: (G1 링크, DK2 관절, 가중치). G1 허리는 좌우 회전만 되므로 숙임은 골반이 함께 따라감
ROTS = [
    ("torso_link", "chest", 0.7),
    ("pelvis", "spine", 0.25),
    ("left_ankle_roll_link", "left_ankle", 0.5),
    ("right_ankle_roll_link", "right_ankle", 0.5),
]
LEG = 0.0
for _a, _b in (("left_hip_roll_link", "left_knee_link"), ("left_knee_link", "left_ankle_pitch_link")):
    _p = np.zeros(3)
    _i = BI[_b]
    _R = np.eye(3)
    _chain = []
    while _i != BI[_a]:
        _chain.append(_i)
        _i = BI[BODIES[_i][1]]
    for _i in reversed(_chain):
        _p = _p + _R @ np.array(BODIES[_i][2])
        _R = _R @ _OFF_ROT[_i]
    LEG += np.linalg.norm(_p)


def forward_kinematics(root_pos, root_rotvec, joints):
    """배치 순기구학. 반환: 위치 (N,B,3), 회전행렬 (N,B,3,3)"""
    n = len(joints)
    pos, rot = np.zeros((n, len(BODIES), 3)), np.zeros((n, len(BODIES), 3, 3))
    pos[:, 0], rot[:, 0] = root_pos, rotvec_to_mat(root_rotvec)
    for i, (_name, parent, off, _q, joint, axis, _lo, _hi) in enumerate(BODIES):
        if parent is None:
            continue
        p = BI[parent]
        pos[:, i] = pos[:, p] + rot[:, p] @ np.array(off, float)
        rot[:, i] = rot[:, p] @ _OFF_ROT[i]
        if joint:
            rot[:, i] = rot[:, i] @ rotvec_to_mat(joints[:, JI[joint], None] * _AXIS[axis])
    return pos, rot


def solve_ik(dirs, rots, loop):
    """프레임마다 [골반 회전벡터 3 + 관절 23]을 구합니다."""
    n, nx = len(dirs), 3 + NJ
    pi, ci = [BI[b[0]] for b in BONES], [BI[b[1]] for b in BONES]
    bw = np.array([b[4] for b in BONES])[:, None]
    ri = [BI[r[0]] for r in ROTS]
    rw = np.array([r[2] for r in ROTS])[:, None, None]
    lo = np.concatenate([np.full(3, -2 * np.pi), LOWER])
    hi = np.concatenate([np.full(3, 2 * np.pi), UPPER])
    eps = 1e-5
    # 비틀림 관절은 뼈 방향만으로 정해지지 않아 튀기 쉬우므로 더 강하게 직전 값에 묶음
    smooth = np.full(nx, 0.08)
    for name in JOINT_NAMES:
        if "shoulder_yaw" in name or "elbow_roll" in name or "hip_yaw" in name:
            smooth[3 + JI[name]] = 0.25

    def residual(xs, prev, f):
        pos, rot = forward_kinematics(np.zeros((len(xs), 3)), xs[:, :3], xs[:, 3:])
        d = pos[:, ci] - pos[:, pi]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return np.concatenate(
            [
                ((d - dirs[f]) * bw).reshape(len(xs), -1),
                ((rot[:, ri] - rots[f]) * rw).reshape(len(xs), -1),
                (xs - prev) * smooth,
                xs[:, 3:] * 0.02,
            ],
            1,
        )

    x = np.zeros(nx)
    x[:3] = Rotation.from_matrix(rots[0][1]).as_rotvec()
    x = np.clip(x, lo + 1e-4, hi - 1e-4)
    out = np.zeros((n, nx))
    for _ in range(2 if loop else 1):
        for f in range(n):
            prev = x.copy()

            def jac(v):
                r = residual(np.concatenate([v[None] + eps * np.eye(nx), v[None] - eps * np.eye(nx)]), prev, f)
                return ((r[:nx] - r[nx:]) / (2 * eps)).T

            nfev = 200 if f == 0 else 40
            sol = least_squares(lambda v: residual(v[None], prev, f)[0], prev, jac, bounds=(lo, hi), max_nfev=nfev)
            out[f] = x = np.clip(sol.x, lo + 1e-4, hi - 1e-4)
    return out


def convert(src, dst, loop, speed, seconds, hold):
    z = np.load(src, allow_pickle=False)
    j = {str(s): i for i, s in enumerate(z["joint_names"])}
    if int(z["fps"]) != SRC_FPS:
        raise ValueError(f"{src}: {SRC_FPS} fps 가 아닙니다")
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
    x = gaussian_filter1d(x, 1.0, axis=0, mode="wrap" if loop else "nearest")

    # 다리 길이 비율로 이동량을 줄임. G1 은 사람보다 작아 속도도 같은 비율로 느려짐
    leg = lambda a, b: np.linalg.norm(rest[j[a]] - rest[j[b]])  # noqa: E731
    scale = LEG / (leg("left_hip", "left_knee") + leg("left_knee", "left_ankle"))
    hips = 0.5 * (pos[:, j["left_hip"]] + pos[:, j["right_hip"]]) * scale
    vel = direction_of(src.stem) * speed * scale

    # 30 fps -> 50 fps
    state = np.concatenate([hips, x], 1)
    if loop:
        cs = CubicSpline(np.arange(n + 1) / SRC_FPS, np.concatenate([state, state[:1]]), bc_type="periodic")
        t = np.arange(int(round(seconds * FPS))) / FPS
        s = cs(t % (n / SRC_FPS))
        s[:, :3] += vel * t[:, None]
    else:
        cs = CubicSpline(np.arange(n) / SRC_FPS, state, bc_type="clamped")
        s = cs(np.arange(int((n - 1) / SRC_FPS * FPS + 1e-6) + 1) / FPS)
        s = np.concatenate([s, np.repeat(s[-1:], int(round(hold * FPS)), 0)])
    root_rv, joints = s[:, 3:6], np.clip(s[:, 6:], LOWER, UPPER)

    # 골반 위치: 양 엉덩이 중심이 DK2 와 같은 곳에 오도록
    p0, _ = forward_kinematics(np.zeros((len(s), 3)), root_rv, joints)
    root = s[:, :3] - 0.5 * (p0[:, BI["left_hip_roll_link"]] + p0[:, BI["right_hip_roll_link"]])
    bp, br = forward_kinematics(root, root_rv, joints)
    # 가장 낮은 발바닥(하위 5% 프레임)을 바닥 z=0 에 맞춤
    feet = [BI["left_ankle_roll_link"], BI["right_ankle_roll_link"]]
    sole = np.concatenate([(bp[:, f, None] + SOLE @ np.swapaxes(br[:, f], -1, -2))[..., 2] for f in feet], 1)
    bp[..., 2] -= np.percentile(sole.min(1), 5)

    dt = 1 / FPS
    q = Rotation.from_matrix(br.reshape(-1, 3, 3)).as_quat().reshape(len(bp), -1, 4)
    for f in range(1, len(q)):  # 쿼터니언 부호 연속
        q[f] *= np.where((q[f] * q[f - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    k = [BI[b] for b in TRACKED]
    dst.parent.mkdir(parents=True, exist_ok=True)
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    np.savez(
        dst,
        fps=np.int64(FPS),
        joint_names=np.array(JOINT_NAMES),
        body_names=np.array(TRACKED),
        joint_pos=f32(joints),
        joint_vel=f32(np.gradient(joints, dt, axis=0)),
        body_pos_w=f32(bp[:, k]),
        body_quat_w_xyzw=f32(q[:, k]),
        body_lin_vel_w=f32(np.gradient(bp, dt, axis=0)[:, k]),
        body_ang_vel_w=f32(angular_velocity(br, dt)[:, k]),
    )
    # 뼈 방향 오차(도), 원본 프레임 기준
    cp, _ = forward_kinematics(np.zeros((n, 3)), x[:, :3], x[:, 3:])
    out = np.stack([cp[:, BI[c]] - cp[:, BI[p]] for p, c, *_ in BONES], 1)
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    err = np.degrees(np.arccos(np.clip((out * dirs).sum(-1), -1, 1)))
    return len(bp), err.mean(), err.max(), np.linalg.norm(vel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", type=Path, default=HERE.parent / "DK2_operator_walk_motion")
    ap.add_argument("--action", type=Path, default=HERE.parent / "DK2_operator_action_motion")
    ap.add_argument("--out", type=Path, default=HERE / "motions_g1")
    ap.add_argument("--only", default="", help="상대 경로에 이 글자가 들어간 것만 변환")
    ap.add_argument("--seconds", type=float, default=10.0, help="반복 동작을 이어 붙일 길이(초)")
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
            n, mean, worst, v = convert(src_root / rel, a.out / kind / rel, kind == "walk", speed, a.seconds, a.hold)
            print(
                f"{kind}/{rel.as_posix():55s} {n:4d}프레임  속도 {v:4.2f} m/s"
                f"  뼈 방향 오차 평균 {mean:4.1f}도 / 최대 {worst:5.1f}도",
                flush=True,
            )


if __name__ == "__main__":
    main()
