"""G1 이 속도와 회전 명령대로 걷고, 멈추고, 제자리에서 도는 환경.

기준 자세는 make_g1_moves.py 가 만든 동작표에서 (속도, 회전, 걸음 위상)으로 찾아 섞습니다.
관측 134개의 모양은 g1_env.py 와 같아서 직진 걷기 모델에서 이어서 학습할 수 있습니다.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from g1_env import G1DK2Env
from g1_move_env_cfg import G1MoveEnvCfg
from g1_path_env import G1PathEnv, rotate

from isaaclab.utils.math import quat_mul, wrap_to_pi


class G1MoveEnv(G1PathEnv):
    cfg: G1MoveEnvCfg

    # ------------------------------------------------------------------ 준비

    def _split_motion(self):
        """부모가 모션을 나누는 자리에서 동작표를 읽습니다."""
        z = np.load(self.cfg.move_file, allow_pickle=False)

        def load(key):
            return torch.tensor(z[key], dtype=torch.float32, device=self.device)

        self.speeds, self.turns, self.freq = load("speeds"), load("turns"), load("freq")
        self.cycle_s = float(z["cycle_s"])
        self.phase_scale = [float(v) for v in z["phase_scale"]]
        self.t_joint, self.t_pos, self.t_quat = load("joint_pos"), load("body_pos"), load("body_quat_xyzw")
        self.n_phase = self.t_joint.shape[2]

        def slope(x):  # 위상 1 만큼 진행할 때의 변화량
            return (torch.roll(x, -1, 2) - torch.roll(x, 1, 2)) * self.n_phase / 2

        self.t_joint_d, self.t_pos_d = slope(self.t_joint), slope(self.t_pos)
        # 각속도 = 2 * dq * conj(q)
        dq, q = slope(self.t_quat), self.t_quat
        v, w, dv, dw = q[..., :3], q[..., 3:], dq[..., :3], dq[..., 3:]
        self.t_ang = 2 * (dv * w - v * dw - torch.cross(dv, v, dim=-1))

        self.speed = self.speeds[-1].item()
        self.move_angle = 0.0
        self.move_vel = torch.tensor([self.speed, 0.0, 0.0], device=self.device)
        self.loop_start, self.loop = 0, self.n_phase
        n, dev = self.num_envs, self.device
        self.phase = torch.zeros(n, device=dev)
        self.vel = torch.zeros(n, device=dev)  # 유령의 지금 속도(m/s)
        self.vel_goal = torch.zeros(n, device=dev)
        self.wait = torch.zeros(n, device=dev)  # 재생: 멈춰 있을 남은 시간
        self.next_stop = torch.zeros(n, dtype=torch.long, device=dev)
        print(f"[DK2] 동작표: 속도 0~{self.speed:.2f} m/s, 회전 +-{math.degrees(self.turns[-1].item()):.0f}도/s")

    def _load_path(self, text: str) -> torch.Tensor:
        path = super()._load_path(text)
        stops = []
        for item in self.cfg.stops.split():
            x, y, seconds = (float(v) for v in item.split(","))
            near = (path - torch.tensor([x, y], device=self.device)).norm(dim=-1).argmin().item()
            stops.append((near, seconds))
        stops.sort()
        stops.append((len(path) + 1000, 0.0))  # 마지막 뒤에는 더 멈출 곳이 없음
        self.stop_at = torch.tensor([s[0] for s in stops], device=self.device)
        self.stop_for = torch.tensor([s[1] for s in stops], device=self.device)
        return path

    # ------------------------------------------------------------------ 동작표에서 기준 자세 찾기

    def _corners(self, vel, turn, phase):
        """(속도, 회전, 위상) 을 둘러싼 표의 8칸 번호와 섞는 비율."""

        def split(value, grid):
            i = (torch.searchsorted(grid, value.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
            return i, ((value - grid[i]) / (grid[i + 1] - grid[i])).clamp(0, 1)

        i, a = split(vel, self.speeds)
        j, b = split(turn, self.turns)
        p = (phase % 1.0) * self.n_phase
        k = p.long() % self.n_phase
        c = p - p.floor()
        out = []
        for di, wi in ((0, 1 - a), (1, a)):
            for dj, wj in ((0, 1 - b), (1, b)):
                for dk, wk in ((0, 1 - c), (1, c)):
                    out.append(((i + di, j + dj, (k + dk) % self.n_phase), wi * wj * wk))
        return out

    @staticmethod
    def _mix(table, corners):
        total = 0.0
        for index, weight in corners:
            x = table[index]
            total = total + x * weight.view((-1,) + (1,) * (x.dim() - 1))
        return total

    def _step_rate(self, vel, turn):
        """1초에 걸음 주기가 몇 번 도는지."""
        c = self._corners(vel, turn, torch.zeros_like(vel))
        f = sum(self.freq[i, j] * w for (i, j, _), w in c)
        return f / self.cycle_s

    def _reference(self, phase, pos, yaw, turn, vel) -> dict:
        c = self._corners(vel, turn, phase)
        rate = self._step_rate(vel, turn)
        offset = rotate(yaw, self._mix(self.t_pos, c))
        quat = self._mix(self.t_quat, c)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        q = torch.zeros_like(quat)
        q[..., 2], q[..., 3] = torch.sin(yaw / 2)[:, None], torch.cos(yaw / 2)[:, None]
        r = rate[:, None, None]
        forward = torch.zeros(len(vel), 1, 3, device=self.device)
        forward[:, 0, 0] = vel
        lin = rotate(yaw, self._mix(self.t_pos_d, c) * r + forward)
        lin[..., 0] -= turn[:, None] * offset[..., 1]
        lin[..., 1] += turn[:, None] * offset[..., 0]
        ang = rotate(yaw, self._mix(self.t_ang, c) * r)
        ang[..., 2] += turn[:, None]
        return {
            "joint_pos": self._mix(self.t_joint, c),
            "joint_vel": self._mix(self.t_joint_d, c) * rate[:, None],
            "body_pos": pos[:, None] + offset,
            "body_quat": quat_mul(q, quat),
            "body_lin": lin,
            "body_ang": ang,
            "phase": self.phase_scale[0] + self.phase_scale[1] * (phase % 1.0),
        }

    # ------------------------------------------------------------------ 명령

    def _random_turn(self):
        self.turn_left = self.turn_left - self.step_dt
        new = self.turn_left <= 0
        r = torch.rand(4, self.num_envs, device=self.device)
        c = self.cfg
        self.turn_left = torch.where(new, c.command_time_s[0] + (c.command_time_s[1] - c.command_time_s[0]) * r[0], self.turn_left)
        vel = self.speed * (0.15 + 0.85 * r[1])
        turn = (2 * r[2] - 1) * self.max_turn
        stand = r[3] < c.stand_ratio
        spin = (r[3] >= c.stand_ratio) & (r[3] < c.stand_ratio + c.spin_ratio)
        straight = r[3] > 1 - c.straight_ratio
        vel = torch.where(stand | spin, 0.0, vel)
        turn = torch.where(stand | straight, 0.0, turn)
        self.vel_goal = torch.where(new, vel, self.vel_goal)
        self.turn_goal = torch.where(new, turn, self.turn_goal)

    def _path_turn(self):
        here = self.pos[:, :2]
        last = len(self.path) - 1
        # 바로 앞 60 cm 안에서만 가까운 점을 찾음 (되돌아 나오는 길을 건너뛰지 않게)
        start = (self.path_s / 0.05).long()
        idx = (start[:, None] + torch.arange(12, device=self.device)).clamp(max=last)
        near = (self.path[idx] - here[:, None]).norm(dim=-1).argmin(-1)
        near = idx.gather(1, near[:, None]).squeeze(1)
        self.path_s = near * 0.05 + 1e-4
        ahead = (near + max(int(self.cfg.look_ahead / 0.05), 1)).clamp(max=last)
        stop = self.stop_at[self.next_stop]
        ahead = torch.minimum(ahead, torch.maximum(stop, near + 1).clamp(max=last))
        to = self.path[ahead] - here
        want = torch.atan2(to[:, 1], to[:, 0])
        error = wrap_to_pi(want - self.yaw)
        # 방향이 많이 틀어져 있으면 먼저 제자리에서 돌고, 맞을수록 빨리 걸음
        speed = self.cfg.walk_speed * torch.cos(error).clamp(min=0) ** 4
        speed = torch.where(error.abs() > 0.6, 0.0, speed)
        # 멈출 곳과 길 끝에서는 미리 속도를 줄임
        left = torch.minimum(stop, torch.full_like(near, last)) - near
        speed = torch.minimum(speed, (2 * self.cfg.accel * 0.4 * (left * 0.05).clamp(min=0)).sqrt() + 0.1)
        at_stop = near >= stop - 1
        self.wait = torch.where(at_stop & (self.wait <= 0), self.stop_for[self.next_stop], self.wait)
        waiting = self.wait > 0
        self.wait = (self.wait - self.step_dt).clamp(min=0)
        done = waiting & (self.wait <= 0)
        self.next_stop = (self.next_stop + done.long()).clamp(max=len(self.stop_at) - 1)
        self.vel_goal = torch.where(waiting, 0.0, speed)
        self.turn_goal = torch.where(waiting, 0.0, (4.0 * error).clamp(-self.max_turn, self.max_turn))
        self.arrived = near >= last - 2

    def _advance(self):
        if self.path is None:
            self._random_turn()
        else:
            self._path_turn()
        dt, c = self.step_dt, self.cfg
        step = math.radians(c.turn_accel_deg) * dt
        self.turn = self.turn + (self.turn_goal - self.turn).clamp(-step, step)
        # 로봇이 뒤처지면 유령도 조금 늦춤
        gap = self._robot_state()["body_pos"][:, 0] - self.ref["body_pos"][:, 0]
        along = gap[:, 0] * torch.cos(self.yaw) + gap[:, 1] * torch.sin(self.yaw)
        goal = self.vel_goal * (1.0 + (along / 0.5).clamp(-c.slow_down, 0.0))
        self.vel = self.vel + (goal - self.vel).clamp(-c.accel * dt, c.accel * dt)
        self.phase = (self.phase + self._step_rate(self.vel, self.turn) * dt) % 1.0
        # 회전 중에는 스텝 가운데의 방향으로 이동
        mid = self.yaw + 0.5 * self.turn * dt
        self.pos = self.pos + torch.stack([torch.cos(mid), torch.sin(mid), torch.zeros_like(mid)], -1) * (self.vel * dt)[:, None]
        self.yaw = wrap_to_pi(self.yaw + self.turn * dt)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        self.ref = self.goal
        target = self.ref["joint_pos"] + self.cfg.action_scale * self.actions
        self.targets = torch.clamp(target, self.lower, self.upper)
        self._advance()
        self.goal = self._reference(self.phase, self.pos, self.yaw, self.turn, self.vel)

    # ------------------------------------------------------------------ 초기화

    def _start_command(self, mask, vel, turn):
        """시작할 때의 속도와 회전. 행동을 더한 환경(g1_skill_env.py)이 고쳐 씁니다."""
        return vel, turn

    def _start_pose(self):
        """길을 따라갈 때 시작할 자리 (n, 2) 와 방향 (n,)."""
        first = self.path[min(6, len(self.path) - 1)] - self.path[0]
        yaw = torch.full_like(self.yaw, math.atan2(first[1].item(), first[0].item()))
        return self.path[0].expand(self.num_envs, 2), yaw

    def _reset_idx(self, env_ids: torch.Tensor):
        G1DK2Env._reset_idx(self, env_ids)
        ids = torch.as_tensor(env_ids, device=self.device).long()
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[ids] = True
        r = torch.rand(5, self.num_envs, device=self.device)
        pos = torch.zeros_like(self.pos)
        if self.path is not None:
            pos[:, :2], yaw = self._start_pose()
            vel, turn = torch.zeros_like(self.vel), torch.zeros_like(self.turn)
        else:
            yaw = (2 * r[0] - 1) * math.pi
            vel = torch.where(r[1] < 0.3, 0.0, self.speed * r[2])  # 가만히 선 상태에서도 시작
            turn = torch.where(r[3] < 0.5, 0.0, (2 * r[4] - 1) * self.max_turn)
        vel, turn = self._start_command(mask, vel, turn)

        def put(name, value):
            old = getattr(self, name)
            value = torch.as_tensor(value, dtype=old.dtype, device=self.device)
            m = mask.view((-1,) + (1,) * (old.dim() - 1))
            setattr(self, name, torch.where(m, value, old))

        put("pos", pos)
        put("yaw", yaw)
        put("vel", vel)
        put("turn", turn)
        put("vel_goal", vel)
        put("turn_goal", turn)
        put("phase", torch.rand_like(self.phase))
        for name in ("turn_left", "path_s", "wait", "next_stop", "arrived"):
            put(name, 0)

        ref = self._reference(self.phase, self.pos, self.yaw, self.turn, self.vel)
        for key in ref:
            m = mask.view((-1,) + (1,) * (ref[key].dim() - 1))
            self.ref[key] = torch.where(m, ref[key], self.ref[key])
            self.goal[key] = torch.where(m, ref[key], self.goal[key])
        self.ref, self.goal = dict(self.ref), dict(self.goal)

        root = self.ref["body_pos"][ids, 0] + self.scene.env_origins[ids]
        root[:, 2] += 0.01
        joint_pos = self.robot.data.default_joint_pos.torch[ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.joint_ids] = self.ref["joint_pos"][ids].clamp(self.lower, self.upper)
        joint_vel[:, self.joint_ids] = self.ref["joint_vel"][ids]
        pose = torch.cat([root, self.ref["body_quat"][ids, 0]], dim=-1)
        vel = torch.cat([self.ref["body_lin"][ids, 0], self.ref["body_ang"][ids, 0]], dim=-1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
