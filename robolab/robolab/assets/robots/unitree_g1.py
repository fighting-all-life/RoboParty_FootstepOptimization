# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 29-DoF articulation and delayed DC-motor actuator configuration."""

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset

from robolab.assets import ISAAC_DATA_DIR
from robolab.assets.robots.roboparty_actuators import RobopartyActuatorCfg

# 与 Unitree SDK2 rt/lowstate.motor_state[0..28] 1:1 完全对齐（Sim2Sim / 实机零重排）
G1_29DOF_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# 注意：根连杆是 pelvis，waist_pitch_joint 的子连杆是 torso_link（不可自动拼接后缀）
G1_29DOF_BODY_ORDER = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

# 官方 Unitree G1 电机转子折算惯量 (kg·m^2)
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

G1_29DOF_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=f"{ISAAC_DATA_DIR}/robots/unitree/g1/mjcf/g1_29dof.xml",
        usd_dir=preset(
            default=f"{ISAAC_DATA_DIR}/generated/g1_29dof/mujoco",
            isaacsim_physx=f"{ISAAC_DATA_DIR}/generated/g1_29dof/physx",
            newton_mjwarp=f"{ISAAC_DATA_DIR}/generated/g1_29dof/mujoco",
        ),
        physics_variant=preset(
            default="mujoco",
            isaacsim_physx="physx",
            newton_mjwarp="mujoco",
        ),
        self_collision=True,
        fix_base=False,
        activate_contact_sensors=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            **dict.fromkeys(G1_29DOF_JOINT_ORDER, 0.0),
            "left_hip_pitch_joint": -0.10,
            "right_hip_pitch_joint": -0.10,
            "left_knee_joint": 0.30,
            "right_knee_joint": 0.30,
            "left_ankle_pitch_joint": -0.20,
            "right_ankle_pitch_joint": -0.20,
            "left_shoulder_pitch_joint": 0.30,
            "right_shoulder_pitch_joint": 0.30,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            "left_elbow_joint": 0.97,
            "right_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    joint_ordering=G1_29DOF_JOINT_ORDER,
    body_ordering=G1_29DOF_BODY_ORDER,
    actuators={
        # 必须命名为 "all_joints" 并采用 RobopartyActuatorCfg，满足全部额定力矩/转速奖励接口
        "all_joints": RobopartyActuatorCfg(
            joint_names_expr=[".*"],
            actuator_effort_limit={
                ".*_hip_(pitch|roll|yaw)_joint": 88.0,
                ".*_knee_joint": 139.0,
                ".*_ankle_(pitch|roll)_joint": 50.0,
                "waist_yaw_joint": 88.0,
                "waist_(roll|pitch)_joint": 50.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 25.0,
                ".*_wrist_(pitch|yaw)_joint": 5.0,
            },
            actuator_velocity_limit={
                ".*_hip_(pitch|yaw)_joint": 32.0,
                "waist_yaw_joint": 32.0,
                ".*_(hip_roll|knee)_joint": 20.0,
                ".*_ankle_(pitch|roll)_joint": 37.0,
                "waist_(roll|pitch)_joint": 37.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 37.0,
                ".*_wrist_(pitch|yaw)_joint": 22.0,
            },
            joint_effort_limit={
                ".*_hip_(pitch|roll|yaw)_joint": 88.0,
                ".*_knee_joint": 139.0,
                ".*_ankle_(pitch|roll)_joint": 50.0,
                "waist_yaw_joint": 88.0,
                "waist_(roll|pitch)_joint": 50.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 25.0,
                ".*_wrist_(pitch|yaw)_joint": 5.0,
            },
            joint_velocity_limit={
                ".*_hip_(pitch|yaw)_joint": 32.0,
                "waist_yaw_joint": 32.0,
                ".*_(hip_roll|knee)_joint": 20.0,
                ".*_ankle_(pitch|roll)_joint": 37.0,
                "waist_(roll|pitch)_joint": 37.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 37.0,
                ".*_wrist_(pitch|yaw)_joint": 22.0,
            },
            keep_velocity={
                ".*_hip_(pitch|yaw)_joint": 18.0,
                "waist_yaw_joint": 18.0,
                ".*_(hip_roll|knee)_joint": 12.0,
                ".*_ankle_(pitch|roll)_joint": 20.0,
                "waist_(roll|pitch)_joint": 20.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 20.0,
                ".*_wrist_(pitch|yaw)_joint": 12.0,
            },
            rated_effort={
                ".*_hip_(pitch|roll|yaw)_joint": 35.0,
                ".*_knee_joint": 50.0,
                ".*_ankle_(pitch|roll)_joint": 18.0,
                "waist_yaw_joint": 35.0,
                "waist_(roll|pitch)_joint": 18.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 9.0,
                ".*_wrist_(pitch|yaw)_joint": 2.0,
            },
            rated_velocity={
                ".*_hip_(pitch|yaw)_joint": 16.0,
                "waist_yaw_joint": 16.0,
                ".*_(hip_roll|knee)_joint": 10.0,
                ".*_ankle_(pitch|roll)_joint": 18.0,
                "waist_(roll|pitch)_joint": 18.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 18.0,
                ".*_wrist_(pitch|yaw)_joint": 10.0,
            },
            stiffness={
                ".*_hip_(pitch|roll|yaw)_joint": 100.0,
                ".*_knee_joint": 150.0,
                ".*_ankle_(pitch|roll)_joint": 40.0,
                "waist_yaw_joint": 200.0,
                "waist_(roll|pitch)_joint": 100.0,
                ".*_(shoulder_.*|elbow|wrist_.*)_joint": 40.0,
            },
            damping={
                ".*_hip_(pitch|roll|yaw)_joint": 2.5,
                ".*_knee_joint": 4.0,
                ".*_ankle_(pitch|roll)_joint": 2.0,
                "waist_yaw_joint": 5.0,
                "waist_(roll|pitch)_joint": 4.0,
                ".*_(shoulder_.*|elbow|wrist_.*)_joint": 1.0,
            },
            armature={
                ".*_hip_(pitch|yaw)_joint": ARMATURE_7520_14,
                "waist_yaw_joint": ARMATURE_7520_14,
                ".*_(hip_roll|knee)_joint": ARMATURE_7520_22,
                ".*_ankle_(pitch|roll)_joint": 2.0 * ARMATURE_5020,
                "waist_(roll|pitch)_joint": 2.0 * ARMATURE_5020,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": ARMATURE_5020,
                ".*_wrist_(pitch|yaw)_joint": ARMATURE_4010,
            },
            min_delay=0,
            max_delay=2,
            friction=0.05,
            dynamic_friction=0.05,
            viscous_friction=0.01,
        ),
    },
)
