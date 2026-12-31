"""걷기 + 멈추기 + 제자리 돌기 환경의 설정. 보상은 g1_env_cfg.py 의 값을 물려받습니다."""

from __future__ import annotations

import os

from g1_path_env_cfg import G1PathEnvCfg

from isaaclab.utils.configclass import configclass


@configclass
class G1MoveEnvCfg(G1PathEnvCfg):
    move_file: str = os.environ.get("DK2_MOVE_FILE", "")

    # ---------------- 학습: 무작위 명령 ----------------
    # 명령 종류의 비율 (나머지는 걷기와 돌기를 섞음)
    stand_ratio: float = 0.2
    spin_ratio: float = 0.2
    straight_ratio: float = 0.2
    command_time_s: tuple[float, float] = (1.0, 3.0)
    max_turn_deg: float = 90.0
    accel: float = 2.0  # 속도가 바뀌는 빠르기(m/s^2)
    turn_accel_deg: float = 360.0

    # ---------------- 재생: 정해진 길 ----------------
    walk_speed: float = 1.0  # m/s
    look_ahead: float = 0.25  # 길을 얼마나 앞까지 보고 방향을 잡는지(m). 작을수록 선에 붙음
    # 멈출 곳. "x,y,초 x,y,초"
    stops: str = os.environ.get("DK2_STOPS", "")
