"""G1 통합 모델(걷기, 멈추기, 돌기, 문 차기, 문 열기)을 빈 바닥에서 재생합니다. Isaac Lab 폴더에서 실행합니다.

    isaaclab.bat -p <이 파일>          # 무작위 명령을 따름

모델은 models/g1_skill.pt 입니다. 맵에서 DK2 계획을 실행하는 것은 run_dk2_plan.py 입니다.
"""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "g1_skill.pt"
FILES = {
    "DK2_MOTION_FILE": HERE / "motions_g1/walk/rifle/walk_forward_aim.npz",
    "DK2_MOVE_FILE": HERE / "motions_g1/moves/rifle_aim.npz",
    "DK2_ACTION_FILE": HERE / "motions_g1/moves/rifle_actions.npz",
}


# 동작마다 모델이 따로 있는 새 묶음(train_g1_skills.py 가 만듦). 있으면 이것을 씀
SKILLS = HERE / "models" / "skills"
ABOUT = json.loads((SKILLS / "about.json").read_text(encoding="utf-8")) if (SKILLS / "about.json").is_file() else None
if ABOUT:
    MODEL = SKILLS / "walk.pt"
    FILES.update(DK2_MOVE_FILE=SKILLS / "moves.npz", DK2_ACTION_FILE=SKILLS / "actions.npz")


def set_files():
    for path in (MODEL, *FILES.values()):
        if not path.is_file():
            sys.exit(f"파일이 없습니다: {path}")
    os.environ.update({key: str(path) for key, path in FILES.items()})
    os.environ["DK2_LOG_NAME"] = "dk2_g1skill"


def play_script(isaaclab):
    script = isaaclab.resolve() / "scripts" / "reinforcement_learning" / "play.py"
    if not script.is_file():
        sys.exit(f"{script} 이 없습니다. Isaac Lab 폴더에서 실행하거나 --isaaclab 으로 지정하세요.")
    return script


def launch(script, task, env, env_cfg, argv, num_envs):
    """환경을 등록하고 Isaac Lab 의 play.py 를 그대로 실행합니다."""
    if "pxr" in sys.modules:
        sys.exit("[DK2] USD 라이브러리(pxr)가 Isaac Sim 보다 먼저 불려 왔습니다. 이대로 켜면 충돌합니다.")
    sys.path.insert(0, str(HERE))
    import gymnasium as gym

    gym.register(
        id=task,
        entry_point=env,
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": env_cfg, "rsl_rl_cfg_entry_point": "g1_agent:G1DK2PPORunnerCfg"},
    )
    given = {a.split("=")[0] for a in argv}
    if "--checkpoint" not in given:
        argv += ["--checkpoint", str(MODEL)]
    if "--num_envs" not in given:
        argv += ["--num_envs", str(num_envs)]
    if not given & {"--viz", "--visualizer", "--headless", "--video"}:
        argv += ["--viz", "kit"]
    sys.argv = [str(script), "--rl_library", "rsl_rl", "--task", task, *argv]
    print("[DK2]", " ".join(sys.argv))
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--isaaclab", type=Path, default=Path.cwd(), help="Isaac Lab 폴더 (기본: 현재 폴더)")
    args, rest = ap.parse_known_args()
    script = play_script(args.isaaclab)
    set_files()
    rest += ["env.push_speed=0.0"]
    launch(script, "DK2-Skill-G1-v0", "g1_skill_env:G1SkillEnv", "g1_skill_env_cfg:G1SkillEnvCfg", rest, 4)


if __name__ == "__main__":
    main()
