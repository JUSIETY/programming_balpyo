from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage

world = World(stage_units_in_meters=1.0)

# 배경 불러오기
add_reference_to_stage(
    usd_path=r"C:\Users\dream\Desktop\WARCRIME\background.usdz",
    prim_path="/World/Background"
)

world.reset()

# 시뮬레이션 유지
while simulation_app.is_running():
    world.step(render=True)

simulation_app.close()