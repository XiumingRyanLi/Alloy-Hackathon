"""Local browser test bench for a frozen learned calibration policy.

Live policy decisions in a new MuJoCo episode, not a prerecorded successful run.
No network robot drivers are imported or used.
"""

import argparse
from collections import deque
import time

import numpy as np
import mujoco
from stable_baselines3 import PPO
import viser

from framesafe_sim.viewer import MujocoViserScene, _rotation_wxyz
from .environment import CalibrationEnv, heuristic_action, ACTION_NAMES
from .train import FIXED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--menagerie", required=True)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    model = PPO.load(args.policy, device="cpu")
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="FrameSafe learned probing")
    server.gui.add_markdown("## Break the calibration\nA frozen PPO policy selects the next experiment. "
        "Geometry decides whether it passed. **Simulation only; experimental policy, not promoted.**")
    robot = server.gui.add_dropdown("Robot (unseen during training)", ("panda", "ur5e", "tidybot", "chain5"))
    strategy = server.gui.add_dropdown("Investigator", ("learned", "fixed", "information_gain"))
    fault = server.gui.add_dropdown("Scenario", ("normal", "occluder", "stale", "reference"))
    seed = server.gui.add_number("Scenario seed", initial_value=30001, step=1)
    actions = deque()
    for label, action in (("New random configuration", "random"), ("Reset same configuration", "reset"),
                          ("Run episode", "run"), ("One probe decision", "step"), ("Stop", "stop")):
        server.gui.add_button(label).on_click(lambda _, action=action: actions.append(action))
    panel = server.gui.add_markdown("")
    server.gui.add_markdown("Drag to orbit; right-drag to pan; scroll to zoom. "
        "Sensor readings are synthetic 3D positions with MuJoCo ray visibility. "
        "Arm animation is eased kinematic motion, not torque control. "
        "Changing the robot does not retrain the policy. Reset applies dropdown changes.")
    env = scene = None
    auto = moving = done = False
    step_index = 0
    trace = []
    last_info = {}
    auto_once = False
    beads, capsules = [], {}

    @server.on_client_connect
    def connected(client):
        origin = env.robot.origin if env is not None else np.array((.5, 0, .5))
        client.camera.position = origin+np.array((1.1, -1.6, 1.1))
        client.camera.look_at = origin
        client.camera.up_direction = (0, 0, 1)

    def refresh_panel(status):
        error = last_info.get("held_out_max_mm")
        panel.content = (f"### {status}\n\n**{robot.value} · {strategy.value} · seed {int(seed.value)}**\n\n"
            f"Moves: **{env.moves}/12** · usable samples: **{len(env.known)}** · visible markers: **{env.visible}/4**\n\n"
            f"Held-out max: **{f'{error:.2f} mm' if error is not None else 'not validated'}** · limit **3 mm**\n\n"
            f"Decision: **{last_info.get('reason', 'awaiting probe')}**\n\n"
            + " → ".join(trace[-14:]))

    actions.append("reset")
    while True:
        if actions:
            action = actions.popleft()
            if action in ("reset", "random"):
                auto = moving = done = False
                if action == "random":
                    seed.value = int(np.random.default_rng().integers(40000, 1000000))
                if scene is not None:
                    scene.collision_toggle.remove()
                server.scene.reset()
                env = CalibrationEnv(robots=[robot.value], menagerie=args.menagerie, fault_mode=fault.value)
                obs, _ = env.reset(seed=int(seed.value))
                scene = MujocoViserScene(server, env.robot.model, env.robot.data)
                scene.collision_toggle.value = False
                capsules = {}
                for g in range(env.robot.model.ngeom):
                    if env.robot.model.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                        continue
                    root_name = f"/capsules/{g}"
                    capsules[g] = server.scene.add_frame(root_name, show_axes=False)
                    radius, half = env.robot.model.geom_size[g, :2]
                    server.scene.add_cylinder(root_name+"/shaft", radius=float(radius), height=float(2*half),
                                              color=(160, 185, 220))
                    for j, z in enumerate((-half, half)):
                        server.scene.add_icosphere(root_name+f"/end{j}", radius=float(radius),
                                                  color=(160, 185, 220), position=(0, 0, float(z)))
                beads = []
                for i, colour in enumerate(((255, 55, 55), (55, 255, 80), (60, 100, 255), (255, 255, 255))):
                    beads.append(server.scene.add_icosphere(f"/tracker/bead{i}", radius=.009, color=colour,
                                              position=env.robot.data.site_xpos[env.robot.marker_ids[i]]))
                server.scene.add_icosphere("/tracker/camera", radius=.035, color=(80, 130, 255), position=env.camera)
                server.scene.add_label("/tracker/camera/label", "Synthetic 3D tracker", position=(0, 0, .06))
                trace, last_info, step_index = [], {}, 0
                for client in server.get_clients().values():
                    connected(client)
                refresh_panel("Ready — configuration not calibrated")
            elif action == "run":
                auto = not done
            elif action == "stop":
                auto = False
            elif action == "step" and not moving and not done:
                auto = False
                auto_once = True
            else:
                continue
        else:
            auto_once = False
        if env is None:
            continue
        if moving:
            u = min(1., (time.monotonic()-motion_started)/duration)
            blend = 10*u**3-15*u**4+6*u**5
            env.robot.data.qpos[:] = q0+(q1-q0)*blend
            env.robot.forward()
            if u >= 1:
                moving = False
        elif (auto or auto_once) and not done:
            if strategy.value == "learned":
                choice = int(model.predict(obs, deterministic=True)[0])
            elif strategy.value == "fixed":
                choice = FIXED[min(step_index, len(FIXED)-1)]
            else:
                choice = heuristic_action(env)
            q0 = env.robot.data.qpos.copy()
            obs, _, terminal, truncated, last_info = env.step(choice)
            q1 = env.robot.data.qpos.copy()
            delta = np.max(np.abs(q1[env.robot.qadr]-q0[env.robot.qadr]))
            duration = max(.3, 1.875*delta/np.radians(8), np.sqrt(5.8*delta/np.radians(15)))
            motion_started = time.monotonic()
            moving = delta > .0001
            done = terminal or truncated
            trace.append(ACTION_NAMES[choice]); step_index += 1
            refresh_panel("Calibration accepted" if env.accepted else "Stopped / rejected" if done else "Policy is probing")
            auto_once = False
        scene.update()
        for i in range(4):
            beads[i].position = env.robot.data.site_xpos[env.robot.marker_ids[i]]
        for g, handle in capsules.items():
            handle.position = env.robot.data.geom_xpos[g]
            handle.wxyz = _rotation_wxyz(env.robot.data.geom_xmat[g])
        time.sleep(1/40)


if __name__ == "__main__":
    main()
