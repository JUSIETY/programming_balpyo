"""Door Kickers 2 에서 그린 계획을 읽어, 그 맵에서 G1 이 실행하게 합니다. Isaac Lab 폴더에서 실행합니다.

    isaaclab.bat -p <이 파일> --map wooddoorsareeasy
    isaaclab.bat -p <이 파일> --map wooddoorsareeasy --unit 2 --speed 0.8

게임에서 그 맵의 계획을 저장해 두면 가장 최근 것을 읽습니다. 모델은 models/g1_skill.pt 를 씁니다.
맵, 적, 문과 가구, 트리거, 적의 AI 규칙은 실행할 때마다 설치된 게임에서 불러옵니다. 미리 변환해 둘 것이 없습니다.
"""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dk2_game import GAME, load_map  # noqa: E402
from plan_steps import make_steps, show  # noqa: E402
from play_g1_skill import ABOUT, MODEL, SKILLS, launch, play_script, set_files  # noqa: E402
from read_dk2_plan import PLANS, newest_plan, read_plan  # noqa: E402

class Tee:
    """화면에 나오는 글을 파일에도 남김."""

    def __init__(self, out, file):
        self.out, self.file = out, file

    def write(self, text):
        self.file.write(text)
        self.file.flush()
        return self.out.write(text)

    def __getattr__(self, name):
        return getattr(self.out, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="wooddoorsareeasy", help="맵 이름")
    ap.add_argument("--unit", type=int, default=1, help="몇 번째 요원의 계획을 실행할지")
    ap.add_argument("--speed", type=float, default=0.95, help="걷는 속도(m/s)")
    ap.add_argument("--enemy_speed", type=float, default=0.35, help="적의 빠르기(1 = 게임과 같음). 0 이면 로봇 속도에 맞춰 자동")
    ap.add_argument("--plan", type=Path, help="계획 파일. 안 쓰면 그 맵의 가장 최근 계획")
    ap.add_argument(
        "--enemies", choices=["map", "move", "none"], default="map",
        help="map: 맵에 배치된 적, move: 그 적들이 근처를 돌아다님, none: 적 없음",
    )
    ap.add_argument("--steps_only", action="store_true", help="할 일 목록만 출력하고 끝냄")
    ap.add_argument("--arm_collision", action="store_true", help="팔도 벽과 문에 부딪히게 함")
    ap.add_argument("--no_reaction", action="store_true", help="적이 로봇을 보거나 소리를 들어도 반응하지 않음")
    ap.add_argument("--restart", action="store_true", help="총에 맞아 쓰러지면 임무를 처음부터 다시 함")
    ap.add_argument("--hear_through_walls", action="store_true", help="게임처럼 적이 벽 너머 소리도 들음")
    ap.add_argument("--weapon", default="", help="손에 들 총의 게임 이름. 예: M4A1 (기본: 레인저 돌격병의 총)")
    ap.add_argument("--view", choices=["top", "follow"], default="follow", help="top: 게임처럼 위에서, follow: 로봇 뒤에서")
    ap.add_argument("--height", type=float, default=11.0, help="--view top 일 때 카메라 높이(m)")
    ap.add_argument("--record", action="store_true", help="창 없이 빠르게 돌려 게임 시점의 영상을 videos 폴더에 저장")
    ap.add_argument("--close", action="store_true", help="--record 와 함께: 로봇을 크게 잡고 따라다니며 찍음")
    ap.add_argument("--minutes", type=float, default=10.0, help="영상의 최대 길이(분)")
    ap.add_argument("--fov", type=float, default=120.0, help="로봇의 시야각(도). 게임 요원은 90")
    ap.add_argument("--get_up", action="store_true", help="넘어지면 그 자리에 다시 세워 이어서 함")
    ap.add_argument("--no_fight", action="store_true", help="총격전 없이 계획만 실행함")
    ap.add_argument("--no_damage", action="store_true", help="로봇이 총에 맞아도 쓰러지지 않음")
    ap.add_argument("--simple_enemies", action="store_true", help="적을 게임 애니메이션 없이 정해진 자세로만 그림")
    ap.add_argument("--no_props", action="store_true", help="총과 수류탄을 손에 쥐지 않음")
    ap.add_argument("--no_experts", action="store_true", help="동작별 전문가 없이 통합 모델 하나만 씀")
    ap.add_argument("--no_events", action="store_true", help="맵의 트리거, 증원, 폭탄 타이머를 멈춤")
    ap.add_argument("--game", type=Path, default=GAME, help="Door Kickers 2 가 설치된 폴더")
    ap.add_argument("--isaaclab", type=Path, default=Path.cwd(), help="Isaac Lab 폴더 (기본: 현재 폴더)")
    args, rest = ap.parse_known_args()

    if args.simple_enemies:
        os.environ["DK2_SIMPLE_ENEMIES"] = "1"
    if args.record:
        (HERE / "videos").mkdir(exist_ok=True)
        log = open(HERE / "videos" / "last_run.txt", "w", encoding="utf-8", errors="replace")
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    plan_file = args.plan or newest_plan(PLANS, args.map)
    print("[DK2] 계획 파일:", plan_file)
    manifest, map_xml = load_map(args.map, args.enemies != "none", args.game, weapon=args.weapon)
    units = read_plan(plan_file, map_xml)["units"]
    if not 1 <= args.unit <= len(units):
        sys.exit(f"이 계획에는 요원이 {len(units)}명 있습니다. --unit 1~{len(units)}")
    steps, notes = make_steps(units[args.unit - 1], json.loads(manifest.read_text(encoding="utf-8")))
    print(f"[DK2] 요원 {args.unit} 의 할 일")
    show(steps, notes)
    if args.steps_only:
        return

    script = play_script(args.isaaclab)
    steps_file = manifest.with_name("steps.json")
    steps_file.write_text(json.dumps(steps, ensure_ascii=False, indent=1), encoding="utf-8")
    set_files()
    os.environ["DK2_STEPS_FILE"] = str(steps_file)
    os.environ["DK2_MAP_FILE"] = str(manifest)
    os.environ["DK2_PROPS_FILE"] = "" if args.no_props else str(manifest.with_name("props.json"))
    os.environ["DK2_EXPERTS"] = "" if args.no_experts else str(SKILLS if ABOUT else MODEL.with_name("experts"))
    os.environ["DK2_WEAPON"] = args.weapon
    os.environ["DK2_VIEW"] = str(args.height) if args.view == "top" else ""
    if args.record:
        os.environ["DK2_RECORD"] = str(HERE / "videos")
        os.environ["DK2_CLOSE"] = "1" if args.close else ""
        os.environ["ENABLE_CAMERAS"] = "1"
        rest += [f"env.record_minutes={args.minutes}"]
        # 창을 띄우지 않고 영상에 들어갈 장면만 렌더링. 로봇이 하나뿐이라 물리는 CPU 가 더 빠름
        if not any(r.split("=")[0] in ("--viz", "--visualizer") for r in rest):
            rest += ["--viz", "none"]
        if not any(r.split("=")[0] == "--device" for r in rest):
            rest += ["--device", "cpu", "agent.device=cpu"]
    rest += [f"env.fight={not args.no_fight}", f"env.can_die={not args.no_damage}"]
    learned = MODEL.with_name("g1_skill_actions.txt")  # train_g1_night.py 가 모델을 바꿀 때 함께 적음
    known = learned.read_text().strip() if learned.is_file() else "kick_left,kick_right,open"
    os.environ["DK2_KNOWN"] = ",".join(ABOUT["learned"]) if ABOUT else known
    # 허리를 돌려 겨누는 것을 배우지 않은 예전 모델은 멈춰서 몸을 돌림
    rest += [f"env.aim_deg={ABOUT['aim_deg'] if ABOUT else 0.0}"]
    os.environ["DK2_GAME"] = "" if args.no_reaction else str(args.game)
    rest += [f"env.walk_speed={args.speed}", f"env.arm_collision={args.arm_collision}"]
    rest += [f"env.enemies_move={args.enemies == 'move'}", f"env.map_events={not args.no_events}"]
    rest += [f"env.get_up={args.get_up}", f"env.restart={args.restart}", f"env.fov_deg={args.fov}", f"env.enemy_speed={args.enemy_speed}"]
    rest += [f"env.hear_through_walls={args.hear_through_walls}"]
    launch(script, "DK2-Plan-G1-v0", "g1_plan_env:G1PlanEnv", "g1_plan_env_cfg:G1PlanEnvCfg", rest, 1)


if __name__ == "__main__":
    main()
