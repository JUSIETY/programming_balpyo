"""G1 경로 따라가기 학습 / 재생 실행기. Isaac Lab 폴더에서 실행합니다.

직진 걷기를 배운 모델(train_g1_dk2.py 나 auto_train.ps1 의 결과)에서 이어서 학습합니다.

    학습  isaaclab.bat -p <이 파일>
    재생  isaaclab.bat -p <이 파일> --play --path "0,0 4,0 4,4 0,4 0,0"

--path 를 빼고 재생하면 무작위로 휘는 길을 갑니다.
"""

import argparse
import os
import re
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
START_RUN = "0000_from_walk"  # 이름순으로 맨 앞이라, 학습 후 재생할 때는 최신 학습 폴더가 선택됨


def newest_checkpoint(root: Path):
    """가장 최근 학습 폴더의 마지막 체크포인트. model_0 은 학습 전이라 제외."""
    for run in sorted((p for p in root.glob("*") if p.is_dir()), reverse=True):
        found = [(int(m[1]), f) for f in run.glob("model_*.pt") if (m := re.fullmatch(r"model_(\d+)\.pt", f.name))]
        found = [x for x in found if x[0] > 0]
        if found:
            return max(found)[1]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion", default="walk/rifle/walk_forward_aim", help="walk/ 로 시작하는 걷기 모션")
    ap.add_argument("--play", action="store_true", help="가장 최근 학습 결과 재생")
    ap.add_argument("--path", default="", help='재생할 길. 예: "0,0 4,0 4,4" (단위 m, 출발점부터)')
    ap.add_argument("--from_scratch", action="store_true", help="걷기 모델 없이 처음부터 학습")
    ap.add_argument("--isaaclab", type=Path, default=Path.cwd(), help="Isaac Lab 폴더 (기본: 현재 폴더)")
    args, rest = ap.parse_known_args()

    name = args.motion.replace("\\", "/").removesuffix(".npz")
    motion = HERE / "motions_g1" / f"{name}.npz"
    if not motion.is_file():
        sys.exit(f"모션 파일이 없습니다: {motion}")
    if args.path and not args.play:
        sys.exit("--path 는 재생할 때만 씁니다. 학습은 무작위로 휘는 길로 합니다.")
    isaaclab = args.isaaclab.resolve()
    action = "play" if args.play else "train"
    script = isaaclab / "scripts" / "reinforcement_learning" / f"{action}.py"
    if not script.is_file():
        sys.exit(f"{script} 이 없습니다. Isaac Lab 폴더에서 실행하거나 --isaaclab 으로 지정하세요.")

    log_name = "dk2_g1path_" + name.replace("/", "_")
    logs = isaaclab / "logs" / "rsl_rl"
    if args.play and newest_checkpoint(logs / log_name) is None:
        sys.exit("경로 학습 기록이 없습니다. 먼저 --play 없이 학습하세요.")
    if not args.play and not args.from_scratch and "--resume" not in rest:
        walk = newest_checkpoint(logs / ("dk2_g1_" + name.replace("/", "_")))
        if walk is None:
            sys.exit(f"{name} 의 걷기 학습 기록이 없습니다. 먼저 걷기를 학습하거나 --from_scratch 를 붙이세요.")
        start = logs / log_name / START_RUN
        start.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(walk, start / "model_0.pt")
        rest += ["--resume", "--load_run", START_RUN, "--checkpoint", "model_0.pt"]
        print(f"[DK2] 이어받을 걷기 모델: {walk}")

    os.environ["DK2_MOTION_FILE"] = str(motion)
    os.environ["DK2_LOG_NAME"] = log_name
    os.environ["DK2_PATH"] = args.path
    sys.path.insert(0, str(HERE))
    import gymnasium as gym

    gym.register(
        id="DK2-Path-G1-v0",
        entry_point="g1_path_env:G1PathEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "g1_path_env_cfg:G1PathEnvCfg",
            "rsl_rl_cfg_entry_point": "g1_agent:G1DK2PPORunnerCfg",
        },
    )

    argv = [str(script), "--rl_library", "rsl_rl", "--task", "DK2-Path-G1-v0"]
    if args.play:
        if "--num_envs" not in rest:
            argv += ["--num_envs", "1"]
        if not any(a.split("=")[0] in ("--viz", "--visualizer", "--headless", "--video") for a in rest):
            argv += ["--viz", "kit"]
    else:
        if "--num_envs" not in rest:
            argv += ["--num_envs", "2048"]
        if "--max_iterations" not in rest:
            argv += ["--max_iterations", "1000"]
    sys.argv = argv + rest
    print("[DK2]", " ".join(sys.argv))
    print("[DK2] 기록 위치: logs/rsl_rl/" + log_name)
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
