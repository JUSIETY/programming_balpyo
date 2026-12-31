"""DK2 모션 학습 / 재생 실행기. Isaac Lab 폴더에서 Isaac Lab 의 파이썬으로 실행합니다.

    학습  train_dk2.py --motion walk/rifle/walk_forward_aim
    재생  train_dk2.py --motion walk/rifle/walk_forward_aim --play

나머지 인자(--num_envs, --max_iterations, --video 등)는 Isaac Lab 학습 스크립트로 그대로 넘어갑니다.
"""

import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion", required=True, help="motions 폴더 기준 경로. 예: action/door_kick/rifle_door_kick_front")
    ap.add_argument("--mode", choices=["auto", "amp", "track"], default="auto", help="auto: walk=amp, action=track")
    ap.add_argument("--play", action="store_true", help="가장 최근 학습 결과 재생")
    ap.add_argument("--isaaclab", type=Path, default=Path.cwd(), help="Isaac Lab 폴더 (기본: 현재 폴더)")
    args, rest = ap.parse_known_args()

    name = args.motion.replace("\\", "/").removesuffix(".npz")
    motion = HERE / "motions" / f"{name}.npz"
    if not motion.is_file():
        sys.exit(f"모션 파일이 없습니다: {motion}\n먼저 retarget_dk2.py 를 실행하세요.")
    mode = args.mode if args.mode != "auto" else ("amp" if name.startswith("walk/") else "track")

    # 작업을 등록하기 전에 설정해야 함
    os.environ["DK2_MOTION_FILE"] = str(motion)
    os.environ["DK2_LOG_NAME"] = f"dk2_{mode}_{name.replace('/', '_')}"
    sys.path.insert(0, str(HERE))
    import dk2_tasks

    action = "play" if args.play else "train"
    base = args.isaaclab.resolve() / "scripts" / "reinforcement_learning"
    script = base / f"{action}.py" if dk2_tasks.IS_V3 else base / "skrl" / f"{action}.py"
    if not script.is_file():
        sys.exit(f"{script} 이 없습니다. Isaac Lab 폴더에서 실행하거나 --isaaclab 으로 지정하세요.")

    argv = [str(script)]
    if dk2_tasks.IS_V3:
        argv += ["--rl_library", "skrl"]
    elif not args.play and "--headless" not in rest:
        argv += ["--headless"]
    argv += ["--task", "DK2-AMP-Direct" if mode == "amp" else "DK2-Track-Direct"]
    argv += ["--algorithm", "AMP" if mode == "amp" else "PPO"]
    if args.play and "--num_envs" not in rest:
        argv += ["--num_envs", "4"]
    if args.play and mode == "track":
        rest.append("env.reset_strategy=random-start")  # 재생은 동작 처음부터
    sys.argv = argv + rest
    print("[DK2]", " ".join(sys.argv))
    print("[DK2] 기록 위치: logs/skrl/" + os.environ["DK2_LOG_NAME"])
    sys.path.insert(0, str(script.parent))  # 스크립트를 직접 실행한 것과 같게
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
