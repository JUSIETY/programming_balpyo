from pathlib import Path
import numpy as np

ROOT = Path(
    r"C:\Users\dream\Desktop\WARCRIME"
    r"\DK2_operator_walk_motion\unarmed"
)

class Motion:
    def __init__(self, name):
        data = np.load(
            ROOT / f"{name}.npz",
            allow_pickle=False
        )

        self.fps = int(data["fps"])
        self.names = data["joint_names"]
        self.parents = data["parent_index"]

        self.pos = data["joint_pos"][:-1]
        self.rot = data["joint_rot_local_wxyz"][:-1]
        self.rest = data["rest_joint_pos"]

        self.frames = len(self.pos)
        self.duration = self.frames / self.fps

    def sample(self, time):
        frame = (time * self.fps) % self.frames

        i = int(frame)
        j = (i + 1) % self.frames
        alpha = frame - i

        return (
            self.pos[i] * (1 - alpha)
            + self.pos[j] * alpha
        )


motions = {
    "walk": Motion("walk_forward"),
    "run": Motion("run_forward"),
    "crouch_walk": Motion("crouch_walk_forward"),
}


if __name__ == "__main__":
    for name, motion in motions.items():
        print(name, motion.pos.shape)