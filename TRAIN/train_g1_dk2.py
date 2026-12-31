"""G1 + DK2 모션 학습 / 재생 실행기. Isaac Lab 폴더에서 실행합니다.

    학습  isaaclab.bat -p <이 파일> --motion walk/unarmed/walk_forward
    재생  isaaclab.bat -p <이 파일> --motion walk/unarmed/walk_forward --play

나머지 인자(--num_envs, --max_iterations, --video 등)는 Isaac Lab 스크립트로 그대로 넘어갑니다.
"""

import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion", required=True, help="motions_g1 폴더 기준 경로. 예: action/door_kick/rifle_door_kick_front")
    ap.add_argument("--play", action="store_true", help="가장 최근 학습 결과 재생")
    ap.add_argument("--isaaclab", type=Path, default=Path.cwd(), help="Isaac Lab 폴더 (기본: 현재 폴더)")
    args, rest = ap.parse_known_args()

    name = args.motion.replace("\\", "/").removesuffix(".npz")
    motion = HERE / "motions_g1" / f"{name}.npz"
    if not motion.is_file():
        sys.exit(f"모션 파일이 없습니다: {motion}\n먼저 retarget_g1.py 를 실행하세요.")
    action = "play" if args.play else "train"
    script = args.isaaclab.resolve() / "scripts" / "reinforcement_learning" / f"{action}.py"
    if not script.is_file():
        sys.exit(f"{script} 이 없습니다. Isaac Lab 폴더에서 실행하거나 --isaaclab 으로 지정하세요.")

    # g1_env_cfg.py 와 g1_agent.py 가 읽는 값. 작업을 등록하기 전에 정해야 함
    os.environ["DK2_MOTION_FILE"] = str(motion)
    os.environ["DK2_LOG_NAME"] = "dk2_g1_" + name.replace("/", "_")
    sys.path.insert(0, str(HERE))
    import gymnasium as gym

    gym.register(
        id="DK2-Track-G1-v0",
        entry_point="g1_env:G1DK2Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "g1_env_cfg:G1DK2EnvCfg",
            "rsl_rl_cfg_entry_point": "g1_agent:G1DK2PPORunnerCfg",
        },
    )

    argv = [str(script), "--rl_library", "rsl_rl", "--task", "DK2-Track-G1-v0"]
    if args.play:
        if "--num_envs" not in rest:
            argv += ["--num_envs", "4"]
        if not any(a.split("=")[0] in ("--viz", "--visualizer", "--headless", "--video") for a in rest):
            argv += ["--viz", "kit"]
        rest.append("env.start_from_zero=true")  # 재생은 동작 처음부터
    sys.argv = argv + rest
    print("[DK2]", " ".join(sys.argv))
    print("[DK2] 기록 위치: logs/rsl_rl/" + os.environ["DK2_LOG_NAME"])
    sys.path.insert(0, str(script.parent))  # 스크립트를 직접 실행한 것과 같게
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
