"""총을 견착한 새 자세로 G1 의 모든 동작을 학습합니다. Isaac Lab 폴더에서 실행합니다.

    isaaclab.bat -p <이 파일> --hours 8
    isaaclab.bat -p <이 파일> --hours 2 --only walk,kick_right

동작마다 모델을 하나씩 따로 학습합니다(걷기, 돌기와 서기, 차기 둘, 열기, 던지기, 커튼). 하나로 합치지 않으므로
한 동작을 더 배워도 다른 동작이 나빠지지 않습니다. 걷기와 돌기는 허리를 돌려 옆을 겨누는 연습을 함께 합니다.

학습 중인 모델은 models/skills_train 에 쌓이고, 다시 실행하면 이어서 합니다. 마지막에 계획과 같은 조건으로 시험을 봐서
실행에 쓰는 models/skills 보다 나은 동작만 바꿉니다. 바꾸기 전의 것은 models/original 에 날짜를 붙여 보관합니다.
"""

import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_g1_night as base  # noqa: E402

MODELS, MOVES = HERE / "models", HERE / "motions_g1" / "moves"
SKILLS, WORK = MODELS / "skills", MODELS / "skills_train"
TABLE, ACTIONS = MOVES / "rifle_aim_hold.npz", MOVES / "rifle_actions_hold.npz"
CLIPS = ["kick_left", "kick_right", "open", "throw", "curtain"]
# 시간 비율. 지난 시험에서 약했던 던지기, 오른발 차기, 돌기에 더 많이 씀
STAGES = {"walk": 0.18, "turn": 0.16, "kick_right": 0.18, "kick_left": 0.12, "open": 0.12, "curtain": 0.07, "throw": 0.17}
LEARNED = 0.85  # 행동을 이만큼 성공하면 배운 것으로 침. 못 배운 행동은 계획에서 결과만 처리함
AIM_DEG = 35.0  # 걸으면서 허리만 돌려 겨누는 범위
base.NIGHT, base.EXPERTS, base.NEW_TABLE = WORK, WORK / "none", TABLE
say = base.say

STEADY = {  # 상체가 도는 속도, 기울기, 위아래와 옆 움직임이 기준에 가까울수록 큰 보상
    "rew_steady_turn": 1.6, "std_steady_turn": 0.4, "rew_steady_tilt": 1.2, "std_steady_tilt": 0.035,
    "rew_steady_bounce": 0.8, "std_steady_bounce": 0.10, "rew_action_rate": -0.04, "twist_deg": AIM_DEG,
}  # fmt: skip
TOUGH = {"push_spin": 0.6, "gain_noise": 0.15}  # 세게 밀치고, 로봇마다 관절 힘을 다르게 함
PRACTICE = {
    "walk": dict(STEADY, **TOUGH, action_ratio=0.0, start_in_action=0.0, start_shaken=0.5, stand_ratio=0.2, spin_ratio=0.15, straight_ratio=0.15, push_speed=0.8),
    "turn": dict(STEADY, **TOUGH, action_ratio=0.0, start_in_action=0.0, start_shaken=0.4, stand_ratio=0.4, spin_ratio=0.45, straight_ratio=0.05, push_speed=0.7),
    "clip": dict(TOUGH, action_ratio=0.9, start_in_action=0.6, start_shaken=0.25, stand_ratio=1.0, spin_ratio=0.0, push_speed=0.5),
}  # fmt: skip
BANK = MODELS / "start_states"  # 계획처럼 동작을 잇다가 모은 상태 (동작이 바뀐 순간, 넘어지기 직전)


def newest(name):
    for folder in (WORK, SKILLS, MODELS / "start_hold"):
        if (folder / f"{name}.pt").is_file():
            return folder / f"{name}.pt"
    sys.exit(f"시작할 모델이 없습니다: {name}")


def make_env(name, args, launcher):
    import numpy as np

    actions = ACTIONS
    if name in CLIPS:  # 그 행동 하나만 든 파일
        z = np.load(ACTIONS, allow_pickle=False)
        actions = WORK / f"only_{name}.npz"
        np.savez(actions, actions=np.array([name]), fps=z["fps"], **{k: z[k] for k in z if k.startswith(name + "_")})
    motion = HERE / "motions_g1" / "walk" / "rifle" / "walk_forward_aim.npz"
    os.environ.update(DK2_MOTION_FILE=str(motion), DK2_MOVE_FILE=str(TABLE), DK2_ACTION_FILE=str(actions))
    from g1_skill_env_cfg import G1SkillEnvCfg

    cfg = G1SkillEnvCfg()
    cfg.motion_file, cfg.move_file, cfg.action_file = str(motion), str(TABLE), str(actions)
    cfg.scene.num_envs, cfg.sim.device = args.num_envs, args.device
    for key, value in PRACTICE.get(name, PRACTICE["clip"]).items():
        setattr(cfg, key, value)
    if (BANK / f"{name}.pt").is_file():
        cfg.start_bank, cfg.bank_file = 0.35, str(BANK / f"{name}.pt")
    launcher(cfg)
    from g1_skill_env import G1SkillEnv

    return G1SkillEnv(cfg)


def trial(env, act, name):
    """계획에서처럼 시켜 보고 (성공률, 상체가 도는 속도) 를 잼. 실행할 때처럼 정말 쓰러졌을 때만 실패.

    쉬운 시험은 모두 100% 라서 차이가 안 보이므로, 시험 중에도 밀치고 관절 힘을 다르게 함."""
    import torch

    n, dev, c = env.num_envs, env.device, env.cfg
    keys = ("start_in_action", "start_shaken", "push_speed", "start_bank", "gain_noise", "max_root_pos_error", "max_root_rot_error", "max_body_pos_error")
    was, pick = [getattr(c, k) for k in keys], env._random_turn
    for key, value in zip(keys, (0.0, 0.0, 0.45, 0.0, 0.1, 1.0, 9.0, 9.0), strict=True):
        setattr(c, key, value)
    clip = env.action_names.index(name) if name in CLIPS else -1
    order = torch.arange(n, device=dev)
    side = torch.where(order % 2 == 0, 1.0, -1.0)
    begin, angle = 1.0 + torch.rand(n, device=dev), 0.3 + 2.0 * torch.rand(n, device=dev)
    aim = 0.6 * torch.where(order % 4 < 2, 1.0, -1.0) * (order % 3 > 0)
    tick, pace = [0], torch.rand(n, device=dev)

    def command():
        t, zero = tick[0] * env.step_dt, torch.zeros(n, device=dev)
        tick[0] += 1
        env.turn_left[:] = 9.0
        env.vel_goal, env.turn_goal = zero, zero.clone()
        if name == "walk":
            env.vel_goal = torch.where((t > begin) & (t < begin + 4), 0.4 + 0.7 * pace, 0.0)
            env.turn_goal = torch.where((t > begin + 0.8) & (t < begin + 3.2), 0.75 * side, 0.0)
        elif name == "turn":
            env.turn_goal = torch.where((t > begin) & (t < begin + angle / 0.87), 0.87 * side, 0.0)
        else:  # 걷거나 돌다가 멈춰서 행동
            env.vel_goal = torch.where((side > 0) & (t < 1.2), 0.8, 0.0)
            env.turn_goal = torch.where((side < 0) & (t > 0.8) & (t < 2.0), 0.87 * torch.where(order % 4 == 1, 1.0, -1.0), 0.0)
            if tick[0] == 125:
                env.want[:] = clip
                env.settle = 0.1 + 0.2 * torch.rand(n, device=dev)
        if clip < 0:
            env.twist_goal = torch.where((t > begin + 0.7) & (t < begin + 3.0), aim, 0.0)
        env._run_actions()

    begin_as = env._start_command

    def standing(mask, vel, turn):  # 걷던 도중이 아니라 가만히 선 자세에서 시작
        vel, turn = begin_as(mask, vel, turn)
        return torch.zeros_like(vel), torch.zeros_like(turn)

    with torch.inference_mode():
        env._random_turn, env._start_command = command, standing
        obs = env.reset()[0]["policy"]
        env.vel[:], env.turn[:], env.clip[:], env.want[:] = 0.0, 0.0, -1, -1
        env.episode_length_buf[:] = 0
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        did, spins = torch.zeros_like(alive), []
        for i in range(400):
            busy = env.clip >= 0
            out, _, failed, late, _ = env.step(act(obs))
            obs = out["policy"]
            s = env._robot_state()
            q = s["body_quat"][:, 0]
            fallen = (s["body_pos"][:, 0, 2] < 0.42) | (1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2) < math.cos(math.radians(80)))
            alive &= ~(failed | late | fallen)
            did |= busy & (env.clip < 0) & alive
            if i > 60 and alive.any():
                spins.append((s["body_ang"][alive, 1] - env.ref["body_ang"][alive, 1]).norm(dim=-1).mean())
        env._random_turn, env._start_command = pick, begin_as
        for key, value in zip(keys, was, strict=True):
            setattr(c, key, value)
        env.reset()
    good = alive & did if clip >= 0 else alive
    return float(good.float().mean()), float(torch.stack(spins).mean()) if spins else 9.0


def with_legs(env, runner, act):
    """행동 전문가를 시험할 때, 실행할 때처럼 걷기와 서기는 전용 모델에 맡김."""
    walk, turn = (base.actor_of(runner, newest(k)) for k in ("walk", "turn"))

    def play(obs):
        out = walk(obs)
        i = ((env.clip < 0) & (env.vel < 0.01) & (env.vel_goal < 0.01)).nonzero().squeeze(-1)
        if len(i):
            out[i] = turn(obs[i])
        i = (env.clip >= 0).nonzero().squeeze(-1)
        if len(i):
            out[i] = act(obs[i])
        return out

    return play


def worth(result, name):
    return result[0] - (0.0 if name in CLIPS else 0.15 * result[1])


def show(result):
    return f"성공 {result[0] * 100:.1f}%, 상체 흔들림 {result[1]:.2f} rad/s"


def learn_one(name, env, args, end):
    from tensordict import TensorDict

    runner, start, out = base.make_runner(env, args), newest(name), WORK / f"{name}.pt"
    base.load(runner, start)
    alg = runner.alg

    def policy(obs):
        return alg.actor(TensorDict({"policy": obs}, batch_size=[len(obs)]))

    whole = policy if name not in CLIPS else with_legs(env, runner, policy)

    def exam():
        alg.actor.eval()
        result = trial(env, whole, name)
        alg.actor.train()
        return result

    alg.optimizer.state.clear()
    params = [p for p in alg.actor.parameters() if p.requires_grad]
    if start != out:  # 이 시뮬레이터에 맞게 가치망부터 맞춤
        for p in params:
            p.requires_grad_(False)
        base.set_rate(alg, 1e-3)
        base.learn(runner, args.warmup)
        for p in params:
            p.requires_grad_(True)
        alg.optimizer.state.clear()
    first = exam()
    best, bad, begin, rate = worth(first, name), 0, time.time(), args.rate
    say(f"{name}: 시작 - {show(first)}")
    if start != out:
        runner.save(str(out))
    while time.time() < end - 30:
        t = time.time()
        while time.time() - t < min(args.check, max(end - time.time() - 20, 1)):
            done = min((time.time() - begin) / max(end - begin, 1), 1)
            base.set_rate(alg, rate * (1 - 0.7 * done))  # 뒤로 갈수록 조금씩만 고침
            base.learn(runner, 5)
        result, note = exam(), ""
        if worth(result, name) > best:
            best, bad, note = worth(result, name), 0, "  <- 저장"
            runner.save(str(out))
        elif worth(result, name) < best - 0.15 or bad >= 8:
            base.load(runner, out)
            alg.optimizer.state.clear()
            rate, bad, note = max(rate * 0.6, 1e-5), 0, "  나빠져서 가장 좋았던 모델로 되돌림"
        else:
            bad += 1
        say(f"{name}: {show(result)}{note}")


def install(env, args):
    """실행에 쓰는 모델과 새 모델을 같은 시험으로 견줘서, 나은 것만 바꿈."""
    runner = base.make_runner(env, args)

    def team(folder_of):
        acts = {k: base.actor_of(runner, folder_of(k)) for k in STAGES if folder_of(k) is not None}

        def act(obs):
            out = acts["walk"](obs)
            i = ((env.clip < 0) & (env.vel < 0.01) & (env.vel_goal < 0.01)).nonzero().squeeze(-1)
            if len(i):
                out[i] = acts["turn"](obs[i])
            for c, name in enumerate(env.action_names):
                i = (env.clip == c).nonzero().squeeze(-1)
                if len(i) and name in acts:
                    o = obs[i].clone()  # 자기 행동 하나만 배워서 행동 번호가 0 임
                    o[:, -1] -= 0.25 * c
                    out[i] = acts[name](o)
            return out

        return act

    now = {k: SKILLS / f"{k}.pt" for k in STAGES if (SKILLS / f"{k}.pt").is_file()}
    new = {k: newest(k) for k in STAGES}
    use = dict(new)
    if len(now) == len(STAGES):
        use = dict(now)
        for name in STAGES:  # 한 동작씩 바꿔 끼워 봄
            old = trial(env, team(use.get), name)
            other = trial(env, team({**use, name: new[name]}.get), name)
            better = worth(other, name) > worth(old, name) + 0.005
            say(f"{name}: 지금 {show(old)} / 새 모델 {show(other)}{' -> 바꿈' if better else ''}")
            if better:
                use[name] = new[name]
    rates = {name: trial(env, team(use.get), name) for name in STAGES}
    for name, result in rates.items():
        say(f"실행할 때와 같은 조건 - {name}: {show(result)}")
    if not now and min(rates["walk"][0], rates["turn"][0]) < 0.85:
        say("걷기나 돌기가 아직 부족해서 실행용으로 바꾸지 않았습니다. 다시 실행하면 이어서 학습합니다.")
        return
    write_set(use, {k: round(v[0], 3) for k, v in rates.items()})


def write_set(files, rates):
    """실행용 묶음(모델, 동작표, 시험 결과)을 models/skills 에 씀."""
    data = {k: Path(v).read_bytes() for k, v in files.items()}
    old = SKILLS / "about.json"
    kept = json.loads(old.read_text(encoding="utf-8"))["learned"] if old.is_file() else []
    if SKILLS.is_dir():
        shutil.copytree(SKILLS, MODELS / "original" / f"skills_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    SKILLS.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        (SKILLS / f"{name}.pt").write_bytes(content)
    shutil.copyfile(TABLE, SKILLS / "moves.npz")
    shutil.copyfile(ACTIONS, SKILLS / "actions.npz")
    # 모델은 더 나을 때만 바뀌므로, 지금까지 영상에서 하던 행동은 시험 점수가 기준보다 낮아도 계속 함
    learned = [k for k in CLIPS if rates.get(k, 0) >= LEARNED or k in kept]
    about = {"learned": learned, "aim_deg": AIM_DEG, "success": rates}
    (SKILLS / "about.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"실행용 모델을 바꿨습니다: {SKILLS} (배운 행동: {', '.join(learned) or '없음'})")


def run_all(args, rest):
    begin = datetime.datetime.now()
    end = begin + datetime.timedelta(hours=args.hours)
    WORK.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":  # 이 프로그램이 도는 동안만 절전으로 들어가지 않게 함 (끝나면 원래대로)
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    names = [s for s in STAGES if not args.only or s in args.only.split(",")]
    say(f"학습 시작. 끝나는 시각 {end:%m-%d %H:%M}, 동작: {', '.join(names)}")
    jobs = [(name, STAGES[name]) for name in names] + [("install", 0.0)]
    for i, (name, share) in enumerate(jobs):
        left = (end - datetime.datetime.now()).total_seconds() - 300
        seconds = 600 if name == "install" else max(left * share / sum(s for _, s in jobs[i:]) - 60, 120)
        say(f"---- {name}" + ("" if name == "install" else f": {seconds / 60:.0f}분"))
        command = [
            sys.executable, str(Path(__file__).resolve()), "--stage", name, "--seconds", str(int(seconds)),
            "--num_envs", str(args.num_envs), "--device", args.device, *rest,
        ]  # fmt: skip
        if subprocess.run(command, check=False).returncode:
            say(f"{name} 단계에서 오류가 났습니다. 그때까지 가장 좋았던 모델로 계속합니다.")
    say("모두 끝났습니다.")


def run_stage(args):
    from isaaclab_tasks.utils import launch_simulation

    end, sim = time.time() + args.seconds, []

    def launcher(cfg):
        sim.append(launch_simulation(cfg, args))
        sim[0].__enter__()

    env = make_env(args.stage, args, launcher)
    if args.stage == "install":
        install(env, args)
    else:
        learn_one(args.stage, env, args, end)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=8.0, help="몇 시간 동안 할지")
    ap.add_argument("--only", default="", help="일부 동작만. 예: walk,kick_right")
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--rate", type=float, default=1e-4, help="학습률의 시작값")
    ap.add_argument("--check", type=float, default=300, help="시험 간격(초)")
    ap.add_argument("--warmup", type=int, default=20, help=argparse.SUPPRESS)
    ap.add_argument("--stage", help=argparse.SUPPRESS)
    ap.add_argument("--seconds", type=float, default=600, help=argparse.SUPPRESS)
    if "--stage" not in sys.argv:
        ap.add_argument("--device", default="cuda:0")
        args, rest = ap.parse_known_args()
        rest += ["--rate", str(args.rate), "--check", str(args.check), "--warmup", str(args.warmup)]
        run_all(args, rest)
        return
    from isaaclab_tasks.utils import add_launcher_args

    add_launcher_args(ap)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        run_stage(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        with open(WORK / "log.txt", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        code = 1
    sys.stdout.flush()
    os._exit(code)  # Isaac Sim 이 닫히다가 멈추는 일이 없게 바로 끝냄


if __name__ == "__main__":
    main()
