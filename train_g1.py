import argparse
import sys
import runpy
from pathlib import Path

ROOT = Path(r"C:\Isaac:Lab")
TRAIN = Path(r"C:\Users\dream\Desktop\WARCRIME\TRAIN\train_g1.py")

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--max_iterations", type=int, default=2000)
parser.add_argument("--headless", action="store_true")
unkwon, args = parser.parse_known_args()

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import (
    G1FlatEnvCfg,
)

original_init = G1FlatEnvCfg.__init__


def modified_init(self):
    original_init(self)

    # Sim
    self.sim.dt = 0.005
    self.decimation = 4
    self.episode_length_s = 20.0

    # low speed

    commands = self.commands.base_velocity

    commands.heading_command = False
    commands.rel_staing_envs = 0.2
    commands.rel_heading_envs = 0.0
    commands.resampling_time_s = (5.0, 10.0)

    commands.ranges.lin_vel_x = (0.0, 0.5)
    commands.ranges.lin_vel_y = (0.0, 0.0)
    commands.ranges.ang_vel_z = (0.0, 0.0)
    

    # smaller joint movements
    self.actions.joint_pos.scale = 0.25

    ############################# REWARD 여기 수정해라 ㅇㅅㄲ들아

    weights = {
        "track_lin_vel_xy_exp": 2.0,
        "track_ang_vel_z_exp": 0.5,
        "flat_orientation_l2": -2.0,
        "lin_vel_z_l2": -2.0,
        "ang_vel_xy_l2": -0.1,
        "action_rate_l2": -0.02,
        "dof_torques_l2": -1.0e-5,
        "feet_slide": -0.1,
        "termination_penalty": -200.0,
    }

    for name, weight in weights.items():
        term = getattr(self.rewards, name, None)
        if term is not None:
            term.weight = weight
    
    # disable external disturbances initially
    for name in ("push+_robot", "base_external_force_torque"):
        if hasattr(self.evnts, name):
            setattr(self.events, name, None)

    print("[G1] Custome walking configuration applied")


G1FlatEnvCfg.__post_init__ = modified_init

sys.path.insert(0, str(TRAIN.parent))

sys.argv = [
    str(TRAIN),
    "--task",
    "--task", "Isaac-Velocity-Flat-G1-v0",
    "--num_envs", str(args.num_envs),
    "--max_iterations", str(args.max_iterations),
]

if args.headless:
    sys.argv.append("--headless")

runpy.run_path(str(TRAIN), run_name="__main__")