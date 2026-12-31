"""경로 따라가기 환경의 설정. 보상은 g1_env_cfg.py 의 값을 그대로 물려받습니다."""

from __future__ import annotations

import os

from g1_env_cfg import G1DK2EnvCfg

from isaaclab.utils.configclass import configclass


@configclass
class G1PathEnvCfg(G1DK2EnvCfg):
    episode_length_s = 10.0

    # ---------------- 학습: 무작위로 휘는 길 ----------------
    max_turn_deg: float = 60.0  # 초당 최대 회전(도)
    straight_ratio: float = 0.25  # 직진만 하는 구간의 비율
    turn_time_s: tuple[float, float] = (1.0, 3.0)  # 회전 속도를 이 시간마다 새로 뽑음
    turn_accel_deg: float = 180.0  # 회전 속도가 바뀌는 빠르기(도/초^2)

    # ---------------- 재생: 정해진 길 ----------------
    # "x,y x,y ..." (m). 비어 있으면 무작위 길. 로봇은 (0,0)에서 +x 를 보고 출발
    path: str = os.environ.get("DK2_PATH", "")

    # 로봇이 뒤처지면 기준 동작을 이만큼까지 늦추고, 앞서면 조금 빠르게 함
    slow_down: float = 0.3
    speed_up: float = 0.1
