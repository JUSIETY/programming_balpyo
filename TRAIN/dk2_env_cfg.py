"""DK2 모션용 환경의 설정. 3.x 는 시뮬레이터를 켜기 전에 읽으므로 환경 코드와 나눠 두었습니다."""

import os

from dk2_tasks import IS_V3

from isaaclab.utils.configclass import configclass

if IS_V3:
    from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg
else:
    from isaaclab_tasks.direct.humanoid_amp.humanoid_amp_env_cfg import HumanoidAmpWalkEnvCfg

MOTION_FILE = os.environ.get("DK2_MOTION_FILE", "")


@configclass
class DK2AmpEnvCfg(HumanoidAmpWalkEnvCfg):
    motion_file: str = MOTION_FILE


@configclass
class DK2TrackEnvCfg(DK2AmpEnvCfg):
    # 기본 관측 81 + 기준 몸통까지의 거리 3 + 진행도 1
    observation_space = 85
    # 에피소드는 모션이 끝나면 끝나므로 이 값에는 걸리지 않게 넉넉히 잡음
    episode_length_s = 60.0
    # 기준 동작에서 이만큼(m) 벗어나면 실패
    max_root_error = 0.5
    max_key_body_error = 0.6
    # 관절 목표 = 기준 자세 + action x 이 값(rad). 정책은 균형을 잡는 보정값만 배우면 됨
    action_scale_rad = 1.0
