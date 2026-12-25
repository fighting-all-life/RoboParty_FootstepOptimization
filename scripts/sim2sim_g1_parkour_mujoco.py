# scripts/sim2sim_g1_parkour_mujoco.py
"""Standalone MuJoCo Sim2Sim for G1_29DoF-Parkour with Orbbec Gemini 335 (35 deg) & stairs."""

import argparse
from collections import deque
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG, G1_29DOF_JOINT_ORDER

MJ_GEMINI335_PROFILES = {
    "raw_depth": {
        "pos": "0.100088 0.014053 0.403949",
        "xyaxes": "0.003579 -0.999992 -0.001479 0.572554 0.000837 0.819866",
        "fovy": "60.51",
    },
    "d2c_depth": {
        "pos": "0.101633 0.0 0.402900",
        "xyaxes": "0.0 -1.0 0.0 0.573576 0.0 0.819152",
        "fovy": "55.10",
    },
}


def get_param_vec(mapping: dict[str, float], names: tuple[str, ...]) -> np.ndarray:
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        for pat, val in mapping.items():
            if re.fullmatch(pat, name):
                out[i] = val
    return out


def build_stairs_scene_xml(
    robot_xml: Path, out_xml: Path, camera_mode: str = "raw_depth", step_height: float = 0.14, step_depth: float = 0.30
) -> Path:
    tree = ET.parse(robot_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        compiler.set("meshdir", str((robot_xml.parent / compiler.get("meshdir")).resolve()))

    prof = MJ_GEMINI335_PROFILES[camera_mode]
    torso = root.find(".//body[@name='torso_link']")
    assert torso is not None
    ET.SubElement(torso, "camera", {
        "name": "gemini335_depth",
        "pos": prof["pos"],
        "xyaxes": prof["xyaxes"],
        "fovy": prof["fovy"],
    })

    worldbody = root.find("worldbody")
    assert worldbody is not None
    ET.SubElement(worldbody, "light", {"pos": "0 0 4", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(worldbody, "geom", {
        "name": "floor", "type": "plane", "size": "20 20 0.1", "rgba": "0.75 0.75 0.75 1",
    })
    for k in range(6):
        h = (k + 1) * step_height
        x_center = 1.4 + k * step_depth + 0.5 * step_depth
        ET.SubElement(worldbody, "geom", {
            "name": f"stair_{k}",
            "type": "box",
            "pos": f"{x_center:.3f} 0.0 {0.5 * h:.3f}",
            "size": f"{0.5 * step_depth:.3f} 1.2 {0.5 * h:.3f}",
            "rgba": "0.55 0.62 0.70 1",
        })
    top_h = 6 * step_height
    ET.SubElement(worldbody, "geom", {
        "name": "stair_top",
        "type": "box",
        "pos": f"{1.4 + 6 * step_depth + 1.0:.3f} 0.0 {0.5 * top_h:.3f}",
        "size": f"1.0 1.2 {0.5 * top_h:.3f}",
        "rgba": "0.50 0.58 0.66 1",
    })

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=False)
    return out_xml


class G1Gemini335ParkourPolicy:
    """严格对齐 Gemini 335 35° 配置（depth_range=[0.15,3.0], 8帧×0.2s=1.40s）的双 ONNX 推理类"""

    def __init__(self, depth_onnx: str, actor_onnx: str, q_default: np.ndarray, depth_min=0.15, depth_max=3.0):
        self.depth_sess = ort.InferenceSession(depth_onnx, providers=["CPUExecutionProvider"])
        self.actor_sess = ort.InferenceSession(actor_onnx, providers=["CPUExecutionProvider"])
        self.depth_in = self.depth_sess.get_inputs()[0].name
        self.actor_in = self.actor_sess.get_inputs()[0].name
        self.q_default = q_default.astype(np.float32)
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)

        # 50 Hz 环形缓冲：72 帧，按 (70, 60, 50, 40, 30, 20, 10, 0) 采出 1.40 s 历史
        self.depth_ring = deque([np.ones((18, 32), dtype=np.float32)] * 72, maxlen=72)
        self.depth_latent = np.zeros(256, dtype=np.float32)
        self.depth_offsets = (70, 60, 50, 40, 30, 20, 10, 0)

        self.hist = {
            k: deque([np.zeros(d, dtype=np.float32)] * 8, maxlen=8)
            for k, d in [("ang", 3), ("grav", 3), ("cmd", 3), ("q", 29), ("dq", 29), ("act", 29)]
        }
        self.last_action = np.zeros(29, dtype=np.float32)

    def preprocess_depth_meters(self, raw_depth_m: np.ndarray) -> np.ndarray:
        """输入原始 848×480 (或 64×36) 米制深度图，输出 (18, 32) float32 ∈ [0, 1]"""
        d = cv2.resize(raw_depth_m.astype(np.float32), (64, 36), interpolation=cv2.INTER_NEAREST)
        d = d[18:36, 16:48]  # CropAndResizeCfg(18, 0, 16, 16) -> (18, 32)
        d = np.where((d <= 0.0) | (~np.isfinite(d)), self.depth_max, d)
        d = np.clip(d, self.depth_min, self.depth_max)
        return ((d - self.depth_min) / (self.depth_max - self.depth_min)).astype(np.float32)

    def push_depth_frame(self, raw_depth_m: np.ndarray, run_encoder: bool = True) -> None:
        self.depth_ring.append(self.preprocess_depth_meters(raw_depth_m))
        if run_encoder:
            ring = list(self.depth_ring)
            stack = np.stack([ring[-1 - off] for off in self.depth_offsets], axis=0)  # (8, 18, 32)
            self.depth_latent = self.depth_sess.run(None, {self.depth_in: stack[None, ...]})[0][0]

    def step_50hz(self, ang_vel_b, proj_grav_b, cmd_vx_vy_wz, q_29, dq_29) -> np.ndarray:
        self.hist["ang"].append(np.asarray(ang_vel_b, dtype=np.float32) * 0.25)
        self.hist["grav"].append(np.asarray(proj_grav_b, dtype=np.float32))
        self.hist["cmd"].append(np.asarray(cmd_vx_vy_wz, dtype=np.float32))
        self.hist["q"].append(np.asarray(q_29, dtype=np.float32) - self.q_default)
        self.hist["dq"].append(np.asarray(dq_29, dtype=np.float32) * 0.05)
        self.hist["act"].append(self.last_action.copy())

        proprio = np.concatenate([np.concatenate(list(self.hist[k])) for k in ("ang", "grav", "cmd", "q", "dq", "act")])
        actor_in = np.concatenate([proprio, self.depth_latent], axis=-1)[None, :]
        self.last_action = self.actor_sess.run(None, {self.actor_in: actor_in})[0][0].astype(np.float32)
        return self.q_default + 0.25 * self.last_action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exported_dir", required=True)
    parser.add_argument("--camera_mode", choices=("raw_depth", "d2c_depth"), default="raw_depth")
    parser.add_argument("--xml", default="robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
    parser.add_argument("--step_height", type=float, default=0.14)
    parser.add_argument("--vx", type=float, default=0.6)
    args = parser.parse_args()

    scene_xml = build_stairs_scene_xml(
        Path(args.xml), Path("/tmp/g1_gemini335_stairs_scene.xml"), args.camera_mode, args.step_height
    )
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)

    act_cfg = G1_29DOF_CFG.actuators["all_joints"]
    q_default = np.array([G1_29DOF_CFG.init_state.joint_pos[n] for n in G1_29DOF_JOINT_ORDER], dtype=np.float32)
    kp = get_param_vec(act_cfg.stiffness, G1_29DOF_JOINT_ORDER)
    kd = get_param_vec(act_cfg.damping, G1_29DOF_JOINT_ORDER)
    tau_lim = get_param_vec(act_cfg.actuator_effort_limit, G1_29DOF_JOINT_ORDER)

    data.qpos[0:3] = [0.0, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:36] = q_default
    mujoco.mj_forward(model, data)

    exp = Path(args.exported_dir)
    policy = G1Gemini335ParkourPolicy(str(exp / "depth_parkour.onnx"), str(exp / "parkour.onnx"), q_default)
    renderer = mujoco.Renderer(model, height=36, width=64)
    renderer.enable_depth_rendering()

    cmd = np.array([args.vx, 0.0, 0.0], dtype=np.float32)
    q_target = q_default.copy()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            if step % 4 == 0:
                renderer.update_scene(data, camera="gemini335_depth")
                policy.push_depth_frame(renderer.render(), run_encoder=True)

                rot = Rotation.from_quat(data.qpos[[4, 5, 6, 3]])
                grav_b = rot.inv().apply([0.0, 0.0, -1.0])
                q_target = policy.step_50hz(data.qvel[3:6], grav_b, cmd, data.qpos[7:36], data.qvel[6:35])

            tau = kp * (q_target - data.qpos[7:36]) - kd * data.qvel[6:35]
            data.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
            mujoco.mj_step(model, data)
            step += 1
            if step % 4 == 0:
                viewer.sync()


if __name__ == "__main__":
    main()
