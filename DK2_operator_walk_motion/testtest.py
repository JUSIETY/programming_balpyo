import numpy as numpy
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path
import numpy as np

waindex = int(input(" walk or action? (0: walk, 1: action) : "))

if waindex == 0:
    root = Path(
        r"C:\Users\dream\Desktop\Desktop\WARCRIME\DK2_operator_walk_motion"
    )
else :
    root = Path(
        r"C:\Users\dream\Desktop\Desktop\WARCRIME\DK2_operator_action_motion"
    )
    

files = sorted(root.rglob("*.npz"))

for i, file in enumerate(files):
    print(f"{i:02d}: {file.relative_to(root)}")

index = int(input(" 모션 번호 "))
path = files[index]

fig = plt.figure()  
data = np.load(path)
ax = fig.add_subplot(111, projection="3d")
xyz = data["joint_pos"][:-1]
fps = int(data["fps"])

ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(0, 2)
ax.set_zlim(0, 2)
ax.set_box_aspect((2, 2, 2,))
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
