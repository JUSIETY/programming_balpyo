"""DK2 계획을 맵에서 실행하는 환경의 설정 (재생 전용)."""

from __future__ import annotations

import os

from g1_skill_env_cfg import G1SkillEnvCfg

from isaaclab.envs import ViewerCfg
from isaaclab.utils.configclass import configclass


@configclass
class G1PlanEnvCfg(G1SkillEnvCfg):
    steps_file: str = os.environ.get("DK2_STEPS_FILE", "")  # plan_steps.py 가 만든 할 일 목록
    map_file: str = os.environ.get("DK2_MAP_FILE", "")  # 변환한 맵의 json
    episode_length_s: float = 3600.0
    push_speed: float = 0.0
    walk_speed: float = 0.95
    look_ahead: float = 0.30
    # 넘어지지 않게: 동작 직후에 바로 움직이거나 벽 옆에서 빨리 돌면 균형을 잃음
    turn_deg: float = 50.0  # 도는 속도(도/s)
    big_turn_deg: float = 100.0  # 이보다 많이(도) 돌아야 하면
    big_turn_speed: float = 30.0  # 이 속도(도/s)로 천천히 돎
    aim_turn_deg: float = 88.0  # 적을 향해 도는 속도(도/s)
    calm_s: float = 0.35  # 적을 보고 난 뒤 하던 일로 돌아가기 전에 멈추는 시간(초)
    turn_accel_deg: float = 300.0
    # 적이 움직이고 판단하는 빠르기(1 = 게임과 같음). 0 이면 로봇의 속도 / 게임 요원의 속도(2.28 m/s) 로 자동.
    # 로봇은 게임 요원보다 느리게 걸으므로, 적을 그만큼 늦추면 게임처럼 빠르게 들이닥치는 셈이 됨
    enemy_speed: float = 0.0
    rest_s: float = 0.25  # 차거나 연 뒤에 자세를 잡는 시간
    arm_collision: bool = False  # 팔이 벽과 문에 부딪히게 할지
    known_actions: str = os.environ.get("DK2_KNOWN", "kick_left,kick_right,open")  # 모델이 배운 행동
    fight: bool = True  # 게임의 총 규칙대로 적과 교전 (gunfight.py)
    fov_deg: float = 120.0  # 로봇의 시야각. 게임 요원은 90
    can_die: bool = True  # 로봇의 체력이 0 이 되면 게임처럼 임무를 처음부터 다시 함
    weapon: str = os.environ.get("DK2_WEAPON", "")  # 총의 게임 이름. 비우면 레인저 돌격병의 총
    aim_deg: float = 35.0  # 걸으면서 허리만 돌려 겨누는 범위. 이보다 옆이면 멈춰서 몸을 돌림. 0 이면 항상 멈춤
    enemies_move: bool = False  # 적이 자기 자리 근처를 돌아다니게 함
    game_folder: str = os.environ.get("DK2_GAME", "")  # 적의 규칙을 읽을 게임 폴더. 비우면 적이 반응하지 않음
    get_up: bool = False  # True 면 넘어졌을 때 그 자리에 다시 세워 이어서 함. False 면 넘어진 채로 끝냄
    restart: bool = False  # True 면 총에 맞아 쓰러졌을 때 임무를 처음부터 다시 함. False 면 쓰러진 채로 끝냄
    hear_through_walls: bool = False  # True 면 게임처럼 적이 벽 너머 소리도 들음
    props_file: str = os.environ.get("DK2_PROPS_FILE", "")  # 손에 쥘 게임 소품 목록 (props.py)
    expert_folder: str = os.environ.get("DK2_EXPERTS", "")  # 있으면 그 동작만 전문가 모델로 바꿔서 함
    map_events: bool = True  # 맵에 심어진 트리거, 증원, 폭탄 타이머를 작동시킴
    record_folder: str = os.environ.get("DK2_RECORD", "")  # 비우지 않으면 화면을 이 폴더에 mp4 로 저장
    record_minutes: float = 10.0  # 영상의 최대 길이
    # 로봇을 따라다니는 카메라. DK2_VIEW 가 숫자면 그 높이(m)에서 게임처럼 바로 위에서 내려다봄
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.0, -0.4, float(os.environ["DK2_VIEW"])) if os.environ.get("DK2_VIEW") else (-2.5, -2.5, 4.0),
        lookat=(0.0, 0.0, 0.5), origin_type="asset_root", asset_name="robot"
    )
