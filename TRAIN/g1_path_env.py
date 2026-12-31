"""G1 이 걷기 모션으로 휘는 길을 따라가게 하는 환경.

기준 동작(유령)을 '제자리 걸음'과 '이동'으로 나눈 뒤, 이동 방향을 돌려서 길을 따라가게 합니다.
관측 134개의 모양은 g1_env.py 와 같아서, 직진 걷기를 배운 모델에서 이어서 학습할 수 있습니다.
"""

from __future__ import annotations

import math

import torch
from g1_env import G1DK2Env
from g1_path_env_cfg import G1PathEnvCfg

from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_error_magnitude,
    quat_mul,
    wrap_to_pi,
)


def rotate(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """(N,) 각도로 (N, ..., 3) 벡터를 z 축 둘레로 돌립니다."""
    shape = (-1,) + (1,) * (v.dim() - 2)
    c, s = torch.cos(yaw).view(shape), torch.sin(yaw).view(shape)
    x, y = v[..., 0], v[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y, v[..., 2]], dim=-1)


class G1PathEnv(G1DK2Env):
    cfg: G1PathEnvCfg

    def __init__(self, cfg: G1PathEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._split_motion()
        n, dev = self.num_envs, self.device
        self.max_turn = math.radians(cfg.max_turn_deg)
        # 유령의 상태: 위치(x, y), 방향, 회전 속도, 이동 속도 배율
        self.pos = torch.zeros(n, 3, device=dev)
        self.yaw = torch.zeros(n, device=dev)
        self.turn = torch.zeros(n, device=dev)
        self.rate = torch.ones(n, device=dev)
        self.turn_goal = torch.zeros(n, device=dev)
        self.turn_left = torch.zeros(n, device=dev)  # 다음에 회전 속도를 새로 뽑을 때까지 남은 시간

        self.path = self._load_path(cfg.path) if cfg.path else None
        self.path_s = torch.zeros(n, device=dev)  # 길을 따라 온 거리
        self.arrived = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ref = self._reference(self.frame, self.pos, self.yaw, self.turn, self.rate)
        self.goal = self.ref
        self._markers = None

    # ------------------------------------------------------------------ 준비

    def _split_motion(self):
        """모션에서 정확히 반복되는 구간을 찾고, 앞으로 가는 성분을 떼어냅니다."""
        b = 2  # 양 끝 프레임은 속도 계산이 부정확하므로 건너뜀
        pose = self.m_joint_pos
        lengths = torch.arange(20, self.last_frame - b, device=self.device)
        error = (pose[b + lengths] - pose[b]).abs().amax(-1) + (pose[b + lengths + 1] - pose[b + 1]).abs().amax(-1)
        if error.min() > 0.05:
            raise ValueError("반복되는 구간이 없습니다. walk/ 폴더의 걷기 모션을 쓰세요.")
        k = int(lengths[(error < error.min() + 0.01).nonzero()[0, 0]])
        sel = torch.arange(b, b + k, device=self.device)
        self.loop_start, self.loop = b, k

        root = self.m_body_pos[:, 0]
        vel = (root[b + k] - root[b]) / (k * self.step_dt)
        vel[2] = 0.0
        self.move_vel = vel  # 몸이 바라보는 방향을 기준으로 한 이동 속도
        self.speed = vel.norm().item()
        self.move_angle = math.atan2(vel[1].item(), vel[0].item())  # 옆걸음이면 +-90도

        t = (torch.arange(k, device=self.device) * self.step_dt)[:, None, None]
        local = self.m_body_pos[sel] - vel * t
        center = local[:, 0].mean(0)
        center[2] = 0.0
        self.l_pos = local - center
        self.l_quat = self.m_body_quat[sel]
        self.l_lin = self.m_body_lin[sel] - vel
        self.l_ang = self.m_body_ang[sel]
        print(f"[DK2] 반복 구간 {k * self.step_dt:.2f}초, 이동 속도 {self.speed:.2f} m/s")

    def _load_path(self, text: str) -> torch.Tensor:
        points = [tuple(float(a) for a in p.split(",")) for p in text.split()]
        if len(points) < 2 or any(len(p) != 2 for p in points):
            raise ValueError("--path 는 'x,y x,y ...' 모양으로 점을 두 개 이상 적어야 합니다.")
        p = torch.tensor(points, dtype=torch.float32, device=self.device)
        # 5 cm 간격의 점으로 잘게 나눔
        out = [p[:1]]
        for a, c in zip(p[:-1], p[1:], strict=True):
            m = max(int((c - a).norm().item() / 0.05), 1)
            w = torch.arange(1, m + 1, device=self.device)[:, None] / m
            out.append(a + (c - a) * w)
        return torch.cat(out)

    # ------------------------------------------------------------------ 유령

    def _reference(self, frame, pos, yaw, turn, rate) -> dict:
        """유령이 pos 에서 yaw 를 보고 있을 때 온몸의 기준 자세."""
        k = (frame - self.loop_start) % self.loop
        offset = rotate(yaw, self.l_pos[k])
        q = torch.zeros(len(k), self.l_quat.shape[1], 4, device=self.device)  # xyzw
        q[..., 2], q[..., 3] = torch.sin(yaw / 2)[:, None], torch.cos(yaw / 2)[:, None]
        lin = rotate(yaw, self.l_lin[k] + self.move_vel * rate[:, None, None])
        # 회전하면 중심에서 먼 부위일수록 더 빨리 움직임
        lin[..., 0] -= turn[:, None] * offset[..., 1]
        lin[..., 1] += turn[:, None] * offset[..., 0]
        ang = rotate(yaw, self.l_ang[k])
        ang[..., 2] += turn[:, None]
        table = self.loop_start + k
        return {
            "joint_pos": self.m_joint_pos[table],
            "joint_vel": self.m_joint_vel[table],
            "body_pos": pos[:, None] + offset,
            "body_quat": quat_mul(q, self.l_quat[k]),
            "body_lin": lin,
            "body_ang": ang,
            "phase": table / self.last_frame,
        }

    def _random_turn(self):
        self.turn_left = self.turn_left - self.step_dt
        new = self.turn_left <= 0
        r = torch.rand(3, self.num_envs, device=self.device)
        low, high = self.cfg.turn_time_s
        self.turn_left = torch.where(new, low + (high - low) * r[0], self.turn_left)
        value = (2 * r[1] - 1) * self.max_turn * (r[2] > self.cfg.straight_ratio)
        self.turn_goal = torch.where(new, value, self.turn_goal)

    def _path_turn(self):
        """길 위의 조금 앞을 보고 그쪽으로 돕니다."""
        here = self.pos[:, :2]
        last = len(self.path) - 1
        # 지금까지 온 곳에서 앞으로 1.5 m 안에서만 가장 가까운 점을 찾음 (길이 겹쳐도 헷갈리지 않게)
        start = (self.path_s / 0.05).long()
        idx = (start[:, None] + torch.arange(30, device=self.device)).clamp(max=last)
        near = (self.path[idx] - here[:, None]).norm(dim=-1).argmin(-1)
        near = idx.gather(1, near[:, None]).squeeze(1)
        self.path_s = near * 0.05 + 1e-4
        ahead = (near + int(max(0.5, 0.6 * self.speed) / 0.05)).clamp(max=last)
        to = self.path[ahead] - here
        want = torch.atan2(to[:, 1], to[:, 0]) - self.move_angle
        self.turn_goal = (2.5 * wrap_to_pi(want - self.yaw)).clamp(-self.max_turn, self.max_turn)
        # 거리 대신 길을 따라 온 정도로 판단. 출발점과 도착점이 같은 길도 한 바퀴를 다 돌아야 도착
        self.arrived = near >= last - 3

    def _advance(self):
        """유령을 한 스텝 앞으로 옮깁니다."""
        if self.path is None:
            self._random_turn()
        else:
            self._path_turn()
        step = math.radians(self.cfg.turn_accel_deg) * self.step_dt
        self.turn = self.turn + (self.turn_goal - self.turn).clamp(-step, step)
        # 로봇이 진행 방향으로 얼마나 뒤처졌는지 보고 속도를 조절
        direction = self.yaw + self.move_angle
        gap = self._robot_state()["body_pos"][:, 0] - self.ref["body_pos"][:, 0]
        along = gap[:, 0] * torch.cos(direction) + gap[:, 1] * torch.sin(direction)
        self.rate = 1.0 + (along / 0.5).clamp(-self.cfg.slow_down, self.cfg.speed_up)
        self.pos = self.pos + rotate(self.yaw, self.move_vel * self.rate[:, None]) * self.step_dt
        self.yaw = wrap_to_pi(self.yaw + self.turn * self.step_dt)

    # ------------------------------------------------------------------ 행동

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        self.ref = self.goal  # 직전 관측에서 목표로 보여준 자세가 이번 스텝의 기준
        self.frame += 1
        target = self.ref["joint_pos"] + self.cfg.action_scale * self.actions
        self.targets = torch.clamp(target, self.lower, self.upper)
        self._advance()
        self.goal = self._reference(self.frame + 1, self.pos, self.yaw, self.turn, self.rate)

    # ------------------------------------------------------------------ 관측 / 보상 / 종료

    def _get_observations(self) -> dict:
        s, g = self._robot_state(), self.goal
        self._draw(g)
        root_pos, root_quat = s["body_pos"][:, 0], s["body_quat"][:, 0]
        gravity = torch.zeros_like(root_pos)
        gravity[:, 2] = -1.0
        goal_rot = matrix_from_quat(quat_mul(quat_conjugate(root_quat), g["body_quat"][:, 0]))
        obs = torch.cat(
            [
                quat_apply_inverse(root_quat, gravity),
                quat_apply_inverse(root_quat, s["body_lin"][:, 0]),
                quat_apply_inverse(root_quat, s["body_ang"][:, 0]) * 0.25,
                s["joint_pos"] - g["joint_pos"],
                s["joint_vel"] * 0.05,
                self.actions,
                g["joint_pos"],
                g["joint_vel"] * 0.05,
                quat_apply_inverse(root_quat, g["body_pos"][:, 0] - root_pos),
                goal_rot[..., :2].reshape(self.num_envs, 6),
                g["phase"].unsqueeze(-1),
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        s, r, c = self._robot_state(), self.ref, self.cfg
        root_err = (s["body_pos"][:, 0] - r["body_pos"][:, 0]).norm(dim=-1)
        rot_err = quat_error_magnitude(s["body_quat"][:, 0], r["body_quat"][:, 0])
        body_err = (s["body_pos"] - r["body_pos"]).norm(dim=-1)
        failed = (
            (root_err > c.max_root_pos_error)
            | (rot_err > c.max_root_rot_error)
            | (body_err.amax(-1) > c.max_body_pos_error)
        )
        # 재생할 때는 길 끝에 도착해야 끝남
        finished = self.arrived if self.path is not None else self.episode_length_buf >= self.max_episode_length - 1
        self._failed = failed
        self.extras["log"] = {
            "DK2/root_error_m": root_err.mean(),
            "DK2/heading_error_rad": rot_err.mean(),
            "DK2/body_error_m": body_err.mean(),
        }
        return failed, finished & ~failed

    def _get_rewards(self) -> torch.Tensor:
        s, r, c = self._robot_state(), self.ref, self.cfg

        def track(error_sq, std):
            return torch.exp(-error_sq / std**2)

        joint = (s["joint_pos"] - r["joint_pos"]).square().mean(-1)
        root = (s["body_pos"][:, 0] - r["body_pos"][:, 0]).square().sum(-1)
        root_rot = quat_error_magnitude(s["body_quat"][:, 0], r["body_quat"][:, 0]).square()
        rel = s["body_pos"][:, 1:] - s["body_pos"][:, :1]
        ref_rel = r["body_pos"][:, 1:] - r["body_pos"][:, :1]
        body = (rel - ref_rel).square().sum(-1).mean(-1)
        rot = quat_error_magnitude(s["body_quat"].reshape(-1, 4), r["body_quat"].reshape(-1, 4))
        rot = rot.view(self.num_envs, -1).square().mean(-1)
        lin = (s["body_lin"] - r["body_lin"]).square().sum(-1).mean(-1)
        ang = (s["body_ang"] - r["body_ang"]).square().sum(-1).mean(-1)
        reward = (
            c.rew_joint_pos * track(joint, c.std_joint_pos)
            + c.rew_root_pos * track(root, c.std_root_pos)
            + c.rew_root_rot * track(root_rot, c.std_root_rot)
            + c.rew_body_pos * track(body, c.std_body_pos)
            + c.rew_body_rot * track(rot, c.std_body_rot)
            + c.rew_body_lin_vel * track(lin, c.std_body_lin_vel)
            + c.rew_body_ang_vel * track(ang, c.std_body_ang_vel)
        )
        over = (self.lower - s["joint_pos"]).clamp(min=0) + (s["joint_pos"] - self.upper).clamp(min=0)
        reward = reward + c.rew_action_rate * (self.actions - self.prev_actions).square().sum(-1)
        reward = reward + c.rew_joint_limit * over.sum(-1)
        return reward * self.step_dt + c.rew_termination * self._failed.float() * self.step_dt * 10

    # ------------------------------------------------------------------ 초기화

    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)  # 관절과 버퍼 초기화. 위치와 속도는 아래에서 다시 씀
        ids = torch.as_tensor(env_ids, device=self.device).long()
        n = len(ids)

        def put(old, value):
            new = old.clone()
            new[ids] = value
            return new

        frame = self.loop_start + torch.randint(0, self.loop, (n,), device=self.device)
        yaw = (2 * torch.rand(n, device=self.device) - 1) * math.pi
        pos = torch.zeros(n, 3, device=self.device)
        if self.path is not None:
            first = self.path[min(10, len(self.path) - 1)] - self.path[0]
            yaw[:] = math.atan2(first[1].item(), first[0].item()) - self.move_angle
            pos[:, :2] = self.path[0]
        self.frame[ids] = frame
        self.pos, self.yaw = put(self.pos, pos), put(self.yaw, yaw)
        self.turn, self.rate = put(self.turn, 0.0), put(self.rate, 1.0)
        self.turn_goal, self.turn_left = put(self.turn_goal, 0.0), put(self.turn_left, 0.0)
        self.path_s, self.arrived = put(self.path_s, 0.0), put(self.arrived, False)

        ref = self._reference(self.frame, self.pos, self.yaw, self.turn, self.rate)
        ahead = self.pos + rotate(self.yaw, self.move_vel.expand(self.num_envs, 3)) * self.step_dt
        goal = self._reference(self.frame + 1, ahead, self.yaw, self.turn, self.rate)
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[ids] = True
        for old, new in ((self.ref, ref), (self.goal, goal)):
            for key in new:
                m = mask.view((-1,) + (1,) * (new[key].dim() - 1))
                new[key] = torch.where(m, new[key], old[key])
        self.ref, self.goal = ref, goal
        self.pos = torch.where(mask[:, None], ahead, self.pos)

        root = ref["body_pos"][ids, 0] + self.scene.env_origins[ids]
        root[:, 2] += 0.01
        joint_pos = self.robot.data.default_joint_pos.torch[ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.joint_ids] = ref["joint_pos"][ids].clamp(self.lower, self.upper)
        joint_vel[:, self.joint_ids] = ref["joint_vel"][ids]
        pose = torch.cat([root, ref["body_quat"][ids, 0]], dim=-1)
        vel = torch.cat([ref["body_lin"][ids, 0], ref["body_ang"][ids, 0]], dim=-1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    # ------------------------------------------------------------------ 그리기

    def _draw(self, goal):
        """정해진 길을 재생할 때 길(초록)과 기준 위치(빨강)를 표시합니다."""
        if self.path is None:
            return
        points = self.path[::4]
        if self._markers is None:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            def ball(radius, color):
                return sim_utils.SphereCfg(
                    radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
                )

            self._markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/World/Visuals/path",
                    markers={"path": ball(0.03, (0.1, 0.9, 0.1)), "goal": ball(0.07, (0.9, 0.1, 0.1))},
                )
            )
        origins = self.scene.env_origins
        line = torch.cat([points, torch.full_like(points[:, :1], 0.03)], dim=-1)
        line = (line[None] + origins[:, None]).reshape(-1, 3)
        ghost = goal["body_pos"][:, 0] + origins
        ghost[:, 2] = origins[:, 2] + 0.07
        index = [0] * len(line) + [1] * len(ghost)
        self._markers.visualize(translations=torch.cat([line, ghost]), marker_indices=index)
