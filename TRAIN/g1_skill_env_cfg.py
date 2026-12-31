"""걷기 + 멈추기 + 돌기 + 문 차기 + 문 열기를 한 모델로 배우는 환경의 설정."""

from __future__ import annotations

import os

from g1_move_env_cfg import G1MoveEnvCfg

from isaaclab.utils.configclass import configclass


@configclass
class G1SkillEnvCfg(G1MoveEnvCfg):
    action_file: str = os.environ.get("DK2_ACTION_FILE", "")

    # ---------------- 학습 ----------------
    action_ratio: float = 0.35  # 새 명령을 뽑을 때 행동(차기, 열기)이 나올 확률
    start_in_action: float = 0.4  # 행동 중간에서 시작하는 비율 (어려운 부분을 고르게 배움)
    # 총을 든 팔은 균형을 잡는 데 쓰지 않고 기준 자세 그대로 둠. 안 그러면 손이 총에서 떨어져 휘적거림
    hold_gun: bool = True
    twist_deg: float = 0.0  # 배울 때 허리를 좌우로 이만큼까지 돌려 조준하는 연습을 함 (걸으면서 옆을 겨눌 수 있게)
    settle_s: tuple[float, float] = (0.05, 0.4)  # 멈춘 뒤 행동을 시작하기까지
    push_time_s: tuple[float, float] = (2.0, 5.0)  # 이 시간마다 몸을 한 번 밈 (문이나 벽에 스치는 상황 대비)
    push_speed: float = 0.4  # m/s
    # 흐트러진 자세에서 시작하는 비율. 문을 찬 직후처럼 기울고 밀린 상태에서 다시 균형을 잡는 연습
    start_shaken: float = 0.0

    push_spin: float = 0.0  # 밀 때 함께 주는 회전 속도(rad/s)
    # 로봇마다 관절 힘과 몸통 무게를 이 비율만큼 다르게 함. 다른 시뮬레이터에서도 안 넘어지게
    gain_noise: float = 0.0
    # 계획처럼 동작을 이어서 하다가 모은 상태(동작이 바뀐 순간, 넘어지기 직전)에서 시작하는 비율과 그 파일
    start_bank: float = 0.0
    bank_file: str = ""

    # ---------------- 걸을 때 상체를 덜 흔들게 하는 보상 ----------------
    # 기준 동작의 몸통과 비교해서 가까울수록 큼. 행동(차기, 열기) 중에는 만점으로 침
    rew_steady_turn: float = 0.8  # 몸통이 도는 속도
    std_steady_turn: float = 0.6  # rad/s
    rew_steady_tilt: float = 0.6  # 몸통이 기운 각도
    std_steady_tilt: float = 0.05  # rad
    rew_steady_bounce: float = 0.6  # 몸통이 위아래와 옆으로 움직이는 속도
    std_steady_bounce: float = 0.12  # m/s
