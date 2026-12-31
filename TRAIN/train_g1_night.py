"""G1 동작을 정한 시각까지 자동으로 더 학습합니다. Isaac Lab 폴더에서 실행합니다.

    isaaclab.bat -p <이 파일>                    # 오전 11시까지
    isaaclab.bat -p <이 파일> --until 09:30      # 다른 시각까지
    isaaclab.bat -p <이 파일> --hours 2          # 두 시간만

순서: 걷기 -> 문 차기(좌, 우) -> 문 열기 -> 투척 -> 커튼 을 각각 전문가 모델로 학습하고,
마지막에 여섯 전문가를 한 모델로 합칩니다. 합친 모델이 지금 쓰는 models/g1_skill.pt 보다 시험 점수가 좋을 때만 바꿉니다.
원래 모델은 시작할 때 models/original 폴더에 날짜를 붙여 보관하고, 거기 있는 파일은 덮어쓰거나 지우지 않습니다.
되돌리려면 그 폴더의 g1_skill_*.pt 를 models/g1_skill.pt 로, rifle_aim_*.npz 를 motions_g1/moves/rifle_aim.npz 로 복사하세요.

걷기는 보폭을 키운 새 동작표(moves/rifle_aim_long.npz)로 배우고, 상체가 흔들리지 않는 것을 가장 중요하게 봅니다.

단계마다 가장 좋았던 모델을 models/night 폴더에 저장하므로, 중간에 끄고 다시 실행하면 이어서 합니다.
진행 상황은 models/night/log.txt 에도 적힙니다.
"""

import argparse
import contextlib
import copy
import datetime
import io
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = HERE / "models"
NIGHT = MODELS / "night"
EXPERTS = MODELS / "experts"  # 계획을 실행할 때 그 동작에만 쓰는 전문가 (throw, turn)
MOVES = HERE / "motions_g1" / "moves"
TABLE, NEW_TABLE = MOVES / "rifle_aim.npz", MOVES / "rifle_aim_long.npz"
CLIPS = ["kick_left", "kick_right", "open", "throw", "curtain"]
# 단계와 시간 비율. 마지막 '합치기' 는 반드시 함
STAGES = {"walk": 0.20, "kick_right": 0.17, "kick_left": 0.14, "open": 0.09, "throw": 0.12, "curtain": 0.08, "join": 0.20}
LEARNED = 0.9  # 행동을 이만큼 성공하면 배운 것으로 침. 못 배운 행동은 계획에서 결과만 처리함
CHECK_S = 600  # 이만큼 학습할 때마다 시험을 봄(초)


def say(text):
    line = f"[{datetime.datetime.now():%m-%d %H:%M}] {text}"
    print(line, flush=True)
    with open(NIGHT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- 전체 진행


def keep_original():
    """지금 쓰는 모델과 그 짝인 동작표를 models/original 에 보관. 같은 내용이 이미 있으면 그대로 둠."""
    folder = MODELS / "original"
    folder.mkdir(parents=True, exist_ok=True)
    for now in (MODELS / "g1_skill.pt", TABLE):
        data = now.read_bytes()
        same = [old for old in folder.glob(f"*{now.suffix}") if old.read_bytes() == data]
        copy_to = same[0] if same else folder / f"{now.stem}_{datetime.datetime.now():%Y%m%d_%H%M%S}{now.suffix}"
        if not same:
            copy_to.write_bytes(data)
        say(f"원래 파일 보관됨: {copy_to}")


def run_all(args, rest):
    now = datetime.datetime.now()
    if args.hours:
        end = now + datetime.timedelta(hours=args.hours)
    else:
        hour, minute = (int(v) for v in args.until.split(":"))
        end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        end += datetime.timedelta(days=1) if end <= now else datetime.timedelta(0)
    NIGHT.mkdir(parents=True, exist_ok=True)
    keep_original()
    if os.name == "nt":  # 이 프로그램이 도는 동안만 절전으로 들어가지 않게 함 (끝나면 원래대로)
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    names = [s for s in STAGES if not args.only or s in args.only.split(",")]
    say(f"학습 시작. 끝나는 시각 {end:%m-%d %H:%M}, 단계: {', '.join(names)}")
    for i, name in enumerate(names):
        left = (end - datetime.datetime.now()).total_seconds()
        share = STAGES[name] / sum(STAGES[n] for n in names[i:])
        seconds = max(left * share - 60, 120)
        say(f"---- {name}: {seconds / 60:.0f}분")
        command = [
            sys.executable, str(Path(__file__).resolve()), "--stage", name, "--seconds", str(int(seconds)),
            "--num_envs", str(args.num_envs), "--device", args.device, *rest,
        ]  # fmt: skip
        if subprocess.run(command, check=False).returncode:
            say(f"{name} 단계에서 오류가 났습니다. 그때까지 가장 좋았던 모델로 다음 단계를 계속합니다.")
    say("모두 끝났습니다.")


# ---------------------------------------------------------------- 한 단계


def newest(name):
    """이 단계에서 이어받을 모델: 밤새 학습하던 것이 있으면 그것, 없으면 처음에 준 것."""
    own = NIGHT / f"{name}.pt"
    return own if own.is_file() else MODELS / "start" / f"{name}.pt"


def make_env(name, args, launcher):
    """단계에 맞는 환경. 시뮬레이터를 켠 뒤에 부릅니다."""
    import numpy as np

    os.environ["DK2_MOTION_FILE"] = str(HERE / "motions_g1" / "walk" / "rifle" / "walk_forward_aim.npz")
    os.environ["DK2_MOVE_FILE"] = str(NEW_TABLE)
    actions = MOVES / "rifle_actions.npz"
    if name in CLIPS:  # 그 행동 하나만 든 파일
        z = np.load(actions, allow_pickle=False)
        actions = NIGHT / f"only_{name}.npz"
        np.savez(actions, actions=np.array([name]), fps=z["fps"], **{k: z[k] for k in z if k.startswith(name + "_")})
    os.environ["DK2_ACTION_FILE"] = str(actions)
    from g1_skill_env_cfg import G1SkillEnvCfg

    cfg = G1SkillEnvCfg()
    cfg.motion_file, cfg.move_file = os.environ["DK2_MOTION_FILE"], os.environ["DK2_MOVE_FILE"]
    cfg.action_file = os.environ["DK2_ACTION_FILE"]
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.push_speed = 0.35
    if name == "walk":
        # 멈추기와 돌기를 많이, 그리고 문을 찬 직후처럼 흐트러진 자세에서 자주 시작
        cfg.action_ratio, cfg.start_in_action, cfg.start_shaken = 0.0, 0.0, 0.5
        cfg.stand_ratio, cfg.spin_ratio, cfg.straight_ratio = 0.25, 0.2, 0.3
        # 상체가 도는 속도, 기울기, 위아래와 옆 움직임이 기준(거의 안 흔들림)에 가까울수록 큰 보상
        cfg.rew_steady_turn, cfg.std_steady_turn = 1.6, 0.4
        cfg.rew_steady_tilt, cfg.std_steady_tilt = 1.2, 0.035
        cfg.rew_steady_bounce, cfg.std_steady_bounce = 0.8, 0.10
        cfg.rew_action_rate = -0.04
    elif name in CLIPS:
        cfg.action_ratio, cfg.start_in_action, cfg.start_shaken = 0.6, 0.5, 0.2
        cfg.stand_ratio, cfg.push_speed = 0.5, 0.2
    else:
        cfg.action_ratio, cfg.start_in_action, cfg.start_shaken = 0.45, 0.4, 0.15
    launcher(cfg)
    from g1_skill_env import G1SkillEnv

    return G1SkillEnv(cfg)


def sway(env, act, speed=0.8, seconds=7.0):
    """똑바로 걸을 때 상체가 얼마나 흔들리는지: (좌우 기울기, 비틀림, 앞뒤 기울기) 의 표준편차(도), 회전 속도(rad/s)."""
    import torch
    from isaaclab.utils.math import quat_apply_inverse

    c, pick = env.cfg, env._random_turn
    was = c.start_in_action, c.start_shaken, c.push_speed
    c.start_in_action, c.start_shaken, c.push_speed = 0.0, 0.0, 0.0

    def straight():
        env.vel_goal, env.turn_goal = torch.full_like(env.vel_goal, speed), torch.zeros_like(env.turn_goal)

    env._random_turn = straight
    obs = env.reset()[0]["policy"]
    env.want[:] = -1
    env.episode_length_buf[:] = 0
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    down = torch.zeros(env.num_envs, 3, device=env.device)
    down[:, 2] = -1.0
    lean, spin = [], []
    for i in range(int(seconds / env.step_dt)):
        out, _, failed, _, _ = env.step(act(obs))
        obs = out["policy"]
        alive &= ~failed
        if i * env.step_dt > 2.5:
            s = env._robot_state()
            q = s["body_quat"][:, 1]
            lean.append(torch.rad2deg(torch.asin(quat_apply_inverse(q, down)[:, :2].clamp(-1, 1))))
            spin.append(quat_apply_inverse(q, s["body_ang"][:, 1]))
    env._random_turn = pick
    c.start_in_action, c.start_shaken, c.push_speed = was
    if not alive.any():
        return 99.0, 99.0, 99.0, 9.0
    lean, spin = torch.stack(lean)[:, alive], torch.stack(spin)[:, alive]
    twist = torch.rad2deg(torch.cumsum(spin[..., 2], 0) * env.step_dt)
    return (
        float(lean[..., 1].std(0).mean()), float(twist.std(0).mean()), float(lean[..., 0].std(0).mean()),
        float(spin.norm(dim=-1).mean()),
    )  # fmt: skip


def score(env, act, seconds=8.0, steady=True):
    """정책만으로 돌려 (설명, 점수). 버틴 비율이 가장 중요하고, 그다음은 상체가 안 흔들리는 것."""
    import torch

    with torch.inference_mode():
        kept, rate = survive(env, act, seconds)
        shake = sway(env, act) if steady else None
    text, value = f"버팀 {kept * 100:.1f}%, 보상 {rate:.2f}", kept + 0.01 * rate
    if steady:
        roll, twist, pitch, spin = shake
        text += f", 상체 흔들림 좌우 {roll:.1f} 비틀림 {twist:.1f} 앞뒤 {pitch:.1f}도, {spin:.2f} rad/s"
        value -= 0.25 * spin
    return text, value


def action_rates(env, act):
    """행동마다 성공률: 걷다가 멈춰서 그 행동을 하고, 끝난 뒤 2초까지 넘어지지 않고 서 있는 비율."""
    import torch

    c, pick, count = env.cfg, env._random_turn, len(env.action_names)
    was = c.start_in_action, c.start_shaken, c.push_speed
    c.start_in_action, c.start_shaken, c.push_speed = 0.0, 0.0, 0.0

    def stand():
        env.vel_goal, env.turn_goal = torch.zeros_like(env.vel_goal), torch.zeros_like(env.turn_goal)
        env._run_actions()

    with torch.inference_mode():
        env._random_turn = stand
        obs = env.reset()[0]["policy"]
        which = torch.arange(env.num_envs, device=env.device) % count
        env.want = which.clone()
        env.settle = torch.full_like(env.settle, 0.5)
        env.episode_length_buf[:] = 0
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        did = torch.zeros_like(alive)
        for _ in range(int(8.0 / env.step_dt)):
            busy = env.clip >= 0
            out, _, failed, _, _ = env.step(act(obs))
            obs = out["policy"]
            alive &= ~failed
            did |= busy & (env.clip < 0) & ~failed
        env._random_turn = pick
    c.start_in_action, c.start_shaken, c.push_speed = was
    good = (alive & did).float()
    return {name: float(good[which == i].mean()) for i, name in enumerate(env.action_names)}


def show_rates(rates):
    return ", ".join(f"{k} {v * 100:.0f}%" for k, v in rates.items())


def survive(env, act, seconds):
    import torch

    was = env.cfg.start_in_action
    env.cfg.start_in_action = 0.0
    obs = env.reset()[0]["policy"]
    env.episode_length_buf[:] = 0
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    total, n = 0.0, int(seconds / env.step_dt)
    for _ in range(n):
        out, reward, failed, _, _ = env.step(act(obs))
        obs = out["policy"]
        alive &= ~failed
        total += float(reward.mean())
    env.cfg.start_in_action = was
    return float(alive.float().mean()), total / seconds


def make_runner(env, args):
    import g1_agent
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    from importlib.metadata import version

    cfg = handle_deprecated_rsl_rl_cfg(g1_agent.G1DK2PPORunnerCfg(), version("rsl-rl-lib"))
    return OnPolicyRunner(RslRlVecEnvWrapper(env), cfg.to_dict(), log_dir=None, device=args.device)


def actor_of(runner, file):
    """파일에 든 정책: 관측 -> 행동."""
    import torch
    from tensordict import TensorDict

    net = copy.deepcopy(runner.alg.actor)
    net.load_state_dict(torch.load(file, weights_only=False, map_location=runner.device)["actor_state_dict"])
    net.eval()
    return lambda obs: net(TensorDict({"policy": obs}, batch_size=[len(obs)]))


def learn(runner, rounds):
    """rsl_rl 의 학습. 긴 출력은 버리고 오류가 났을 때만 보여 줍니다."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            runner.learn(num_learning_iterations=rounds, init_at_random_ep_len=True)
    except BaseException:
        print(out.getvalue()[-3000:])
        raise


def load(runner, file):
    """모델을 불러옴. 학습 중에 만들어진 정규화 값은 덮어쓸 수 없는 텐서라서 먼저 새것으로 바꿈."""
    for net in (runner.alg.actor, runner.alg.critic):
        for part in net.modules():
            for key, value in part._buffers.items():
                if value is not None:
                    part._buffers[key] = value.clone()
    runner.load(str(file), map_location=runner.device)


def set_rate(alg, rate):
    alg.schedule, alg.learning_rate = "fixed", rate
    for g in alg.optimizer.param_groups:
        g["lr"] = rate


def specialist(name, env, args, end):
    """전문가 하나를 PPO 로 더 학습. 시험 점수가 가장 좋은 것만 남깁니다."""
    from tensordict import TensorDict

    runner, start, out = make_runner(env, args), newest(name), NIGHT / f"{name}.pt"
    load(runner, start)
    alg = runner.alg
    alg.actor.eval()

    def policy(obs):
        return alg.actor(TensorDict({"policy": obs}, batch_size=[len(obs)]))

    steady = name == "walk"

    def exam():
        text, value = score(env, policy, steady=steady)
        if steady:
            return text, value
        rates = action_rates(env, policy)
        return f"성공 {rates[name] * 100:.1f}%, {text}", rates[name] + 0.3 * value

    text, best = exam()
    say(f"{name}: 시작 - {text}")
    if start != out:
        # 이 시뮬레이터에 맞게 가치망부터 맞춤 (안 그러면 첫 학습에서 정책이 망가짐)
        params = [p for p in alg.actor.parameters() if p.requires_grad]
        for p in params:
            p.requires_grad_(False)
        alg.optimizer.state.clear()
        set_rate(alg, 1e-3)
        learn(runner, args.warmup)
        for p in params:
            p.requires_grad_(True)
        alg.optimizer.state.clear()
        runner.save(str(out))
    check = min(args.check, max((end - time.time()) / 5, 20))
    begin, lr, bad = time.time(), args.rate * (3.0 if name in ("throw", "curtain") else 1.0), 0  # 처음 배우는 동작은 크게
    while time.time() < end - 30:
        set_rate(alg, lr * (1.0 - 0.7 * min((time.time() - begin) / max(end - begin, 1), 1)))
        t = time.time()
        while time.time() - t < min(check, max(end - time.time() - 30, 1)):
            learn(runner, 20)
        alg.actor.eval()
        text, now = exam()
        alg.actor.train()
        note = ""
        if now > best:
            best, bad, note = now, 0, "  <- 저장"
            runner.save(str(out))
            if (EXPERTS / f"{name}.pt").is_file():  # 실행할 때 쓰는 전문가도 새것으로
                shutil.copyfile(out, EXPERTS / f"{name}.pt")
        elif now < best - 0.12 or bad >= 6:
            load(runner, out)
            alg.optimizer.state.clear()
            lr, bad, note = max(lr * 0.6, 1e-5), 0, "  나빠져서 가장 좋았던 모델로 되돌림"
        else:
            bad += 1
        say(f"{name}: {text}{note}")


def join(env, args, end):
    """여섯 전문가의 행동을 한 모델이 따라 하게 합니다(DAgger). 상황은 학생이 직접 움직여서 만듭니다."""
    import torch
    from tensordict import TensorDict

    runner = make_runner(env, args)
    teachers = [actor_of(runner, newest(n)) for n in CLIPS]
    walker = actor_of(runner, newest("walk"))
    turner = actor_of(runner, EXPERTS / "turn.pt") if (EXPERTS / "turn.pt").is_file() else None
    current = MODELS / "g1_skill.pt"
    student = runner.alg.actor
    own = NIGHT / "join.pt"
    first = own if own.is_file() else current
    student.load_state_dict(torch.load(first, weights_only=False, map_location=args.device)["actor_state_dict"])

    def teach(obs, clip):
        out = walker(obs)
        i = ((clip < 0) & (env.vel < 0.01) & (env.vel_goal < 0.01)).nonzero().squeeze(-1)
        if turner and len(i):  # 서 있거나 제자리에서 돌 때
            out[i] = turner(obs[i])
        for c, teacher in enumerate(teachers):
            i = (clip == c).nonzero().squeeze(-1)
            if len(i):
                o = obs[i].clone()  # 전문가는 자기 행동 하나만 배워서 행동 번호가 0 임
                o[:, -1] -= 0.25 * c
                out[i] = teacher(o)
        return out

    def play(obs):
        return student(TensorDict({"policy": obs}, batch_size=[len(obs)]))

    def exam(act):
        text, value = score(env, act, 14.0)
        rates = action_rates(env, act)
        return f"{show_rates(rates)} / {text}", 2 * sum(rates.values()) / len(rates) + value, rates

    student.eval()
    env.cfg.move_file = str(TABLE)  # 지금 모델은 자기가 배운 동작표로 시험
    env._split_motion()
    text, before, old_rates = exam(actor_of(runner, current))
    say(f"join: 지금 쓰는 모델 - {text}")
    env.cfg.move_file = str(NEW_TABLE)
    env._split_motion()
    text, _, _ = exam(lambda obs: teach(obs, env.clip))
    say(f"join: 전문가들을 바꿔 가며 쓰면 - {text}")
    weights = [p for n, p in student.named_parameters() if "std" not in n]
    opt = torch.optim.Adam(weights, lr=3e-4)
    memory_o, memory_a, best, begin, last = [], [], -1e9, time.time(), time.time()
    best_rates, check = {}, min(args.check, max((end - time.time()) / 5, 20))
    with torch.inference_mode():
        obs = env.reset()[0]["policy"]
    most = max(1_500_000 // env.num_envs, 40)
    while time.time() < end - 60:
        with torch.inference_mode():
            for _ in range(24):
                right = teach(obs, env.clip)
                memory_o.append(obs.clone())
                memory_a.append(right)
                use = play(obs)
                shake = 0.1 * (torch.rand(env.num_envs, 1, device=env.device) < 0.5)
                obs = env.step(use + shake * torch.randn_like(use))[0]["policy"]
        memory_o, memory_a = memory_o[-most:], memory_a[-most:]
        x, y = torch.cat(memory_o), torch.cat(memory_a)
        for g in opt.param_groups:
            g["lr"] = 3e-4 * 0.03 ** min((time.time() - begin) / max(end - begin, 1), 1)
        for _ in range(40):
            i = torch.randint(0, len(x), (8192,), device=env.device)
            loss = torch.nn.functional.smooth_l1_loss(play(x[i]), y[i], beta=0.5)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            opt.step()
        if time.time() - last > check or time.time() > end - 90:
            last = time.time()
            text, now, rates = exam(play)
            with torch.inference_mode():
                obs = env.reset()[0]["policy"]
            note = ""
            if now > best:
                best, best_rates, note = now, rates, "  <- 저장"
                data = torch.load(current, weights_only=False, map_location="cpu")
                data["actor_state_dict"] = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                torch.save(data, own)
            say(f"join: {text}, 오차 {float(loss.detach()):.4f}{note}")
    # 지금 모델이 잘하던 행동이 나빠졌으면 바꾸지 않음
    worse = [k for k, v in old_rates.items() if v >= 0.8 and best_rates.get(k, 0.0) < v - 0.05]
    if worse:
        say(f"join: {', '.join(worse)} 성공률이 떨어져서 바꾸지 않았습니다. 다시 실행하면 이어서 학습합니다.")
    elif best > before:
        keep_original()
        shutil.copyfile(own, current)
        (MODELS / "g1_skill_actions.txt").write_text(",".join(k for k, v in best_rates.items() if v >= LEARNED))
        shutil.copyfile(NEW_TABLE, TABLE)  # 모델과 동작표는 한 쌍
        say(f"join: 점수 {before:.3f} -> {best:.3f}. 새 모델로 바꿨습니다. {show_rates(best_rates)}")
    else:
        say(f"join: 새 모델({best:.3f})이 지금 모델({before:.3f})보다 낫지 않아 바꾸지 않았습니다.")


def run_stage(args):
    from isaaclab_tasks.utils import launch_simulation

    end, sim = time.time() + args.seconds, []

    def launcher(cfg):
        sim.append(launch_simulation(cfg, args))
        sim[0].__enter__()

    env = make_env(args.stage, args, launcher)
    if args.stage == "join":
        join(env, args, end)
    else:
        specialist(args.stage, env, args, end)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", default="11:00", help="끝낼 시각 (기본 11:00)")
    ap.add_argument("--hours", type=float, help="시각 대신 몇 시간 동안 할지")
    ap.add_argument("--only", default="", help="일부 단계만. 예: walk,join")
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--rate", type=float, default=1e-4, help="학습률")
    ap.add_argument("--check", type=float, default=CHECK_S, help="시험 간격(초)")
    ap.add_argument("--warmup", type=int, default=40, help=argparse.SUPPRESS)
    ap.add_argument("--stage", help=argparse.SUPPRESS)
    ap.add_argument("--seconds", type=float, default=600, help=argparse.SUPPRESS)
    if "--stage" not in sys.argv:
        ap.add_argument("--device", default="cuda:0")
        args, rest = ap.parse_known_args()
        rest += ["--rate", str(args.rate), "--check", str(args.check)]
        run_all(args, rest)
        return
    from isaaclab_tasks.utils import add_launcher_args

    add_launcher_args(ap)
    args = ap.parse_args()
    NIGHT.mkdir(parents=True, exist_ok=True)
    code = 0
    try:
        run_stage(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        with open(NIGHT / "log.txt", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        code = 1
    sys.stdout.flush()
    os._exit(code)  # Isaac Sim 이 닫히다가 멈추는 일이 없게 바로 끝냄


if __name__ == "__main__":
    main()
