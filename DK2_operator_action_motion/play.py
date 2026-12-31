import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path

root = Path(
    r"C:\Users\dream\Desktop\WARCRIME\DK2_operator_action_motion"
)

files = sorted(root.rglob("*.npz"))

for i, file in enumerate(files):
    print(f"{i:02d}: {file.relative_to(root)}")

index = int(input("모션 번호 선택: "))
path = files[index]

data = np.load(path)
xyz = data["joint_pos"][:-1]
fps = int(data["fps"])

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(0, 2)
ax.set_box_aspect((2, 2, 2))
ax.set_axis_off()

points = ax.scatter(
    xyz[0, :, 0],
    xyz[0, :, 1],
    xyz[0, :, 2],
    s=35,
    c="black",
    depthshade=False
)

def update(frame):
    p = xyz[frame]
    points._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
    return points,

ani = FuncAnimation(
    fig,
    update,
    frames=len(xyz),
    interval=1000 / fps,
    repeat=True,
    blit=False
)

plt.show()