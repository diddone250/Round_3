# custom/schemes/your_scheme/your_tracker.py
from __future__ import annotations

import numpy as np
import math
import core.algorithms.math
from typing import List

from core.bus.dataflow import Observation, SelfState, Prediction
from core.interfaces.tracker import Tracker, register_tracker
from core.bus import public_bus, PublicMessages
from core.algorithms.filters import ExtendedKalmanFilter
from config import cfg
from core.bus.dataflow import ShotSolution
from core.entities.property.entity_types import EntityType, TargetType
from custom.components.traj_solvers import tjurm_traj_solver

@register_tracker("06max_")
class YourTracker(Tracker):
    description = "我的方案：8维EKF(维护敌方完整状态) + 数学推导所有瞄准参数"
    #大一统,直接 x,y,z,θ,vx,vy,vz,w;只需要维护车子中心就行

    def __init__(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True

        # 8维EKF状态（全为敌方状态）: [x, y, z, theta, vx, vy, vz, omega]
        self.ekf = ExtendedKalmanFilter(state_dim=8)
        
        # 过程噪声参数
        self.q_acc = 0.5        # 平移加速度噪声
        self.q_alpha = 50.0     # 角加速度噪声（调大以便快速响应大陀螺）
        
        # 观测噪声
        self.r_xyz = 0.05
        self.r_theta = 0.05

        self.bullet_speed = cfg.bullet._17mm.speed
        self.system_delay = 0.1

        # 车型参数
        self.radius = 0.2
        self.armor_gap = math.pi / 2.0
        self.z_offset = 0.0
        self.num_armors = 4

        # 用于计算我方云台角速度的历史状态
        self.last_yaw = 0.0
        self.last_pitch = 0.0

        self.shotSolver = tjurm_traj_solver.TjurmTrajSolver()

    def reset(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True
        self.ekf = ExtendedKalmanFilter(state_dim=8)
        self.last_yaw = 0.0
        self.last_pitch = 0.0

    def _set_car_params(self, entity_type):
        if entity_type == EntityType.Outpost:
            self.radius = 0.275
            self.armor_gap = 2.0 * math.pi / 3.0
            self.z_offset = 0.0
            self.num_armors = 3
        elif entity_type == EntityType.Hero:
            self.radius = 0.23
            self.armor_gap = math.pi / 2.0
            self.z_offset = 0.0
            self.num_armors = 4
        else:
            self.radius = 0.2
            self.armor_gap = math.pi / 2.0
            self.z_offset = 0.0
            self.num_armors = 4

    def step(self, obs: Observation, self_state: SelfState) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        current_time = obs.timestamp

        # 1. 选最正对的板作为观测基准
        best_armor = None
        max_point = -2.0
        for armor in obs.obs_armors:
            R_mat = core.algorithms.math.rpy_to_R(armor.rel_rpy)
            n = R_mat[:, 0]
            sight = -armor.rel_pos
            n_norm = n / np.linalg.norm(n)
            sight_norm = sight / np.linalg.norm(sight)
            point = np.dot(n_norm, sight_norm)
            if point > max_point:
                max_point = point
                best_armor = armor

        self._set_car_params(best_armor.entity_type)

        
        R_mat = core.algorithms.math.rpy_to_R(best_armor.rel_rpy)
        normal = R_mat[:, 0]
        car_center = np.array(best_armor.rel_pos) - normal * self.radius
        current_angle = math.atan2(normal[1], normal[0])#current_angle = sgn(pitch) * yaw

        # 2. 第一帧初始化
        if self.first_frame or self.last_time is None:
            self.ekf.x = np.zeros(8)
            self.ekf.x[0:3] = car_center
            self.ekf.x[3] = current_angle
            self.ekf.P = np.eye(8) * 10.0
            self.ekf.P[7, 7] = 100.0
            
            self.last_time = current_time
            self.last_pos = car_center
            self.first_frame = False
            return []

        dt = current_time - self.last_time
        if dt <= 1e-5:
            return []

        # 3. 构造 8 维 EKF 矩阵
        F = np.block([[np.eye(4),np.eye(4) * dt],[np.zeros((4,4)),np.eye(4)]])

        # 过程噪声 (包含位置-速度，角度-角速度交叉项)
        Q = np.zeros((8, 8))
        I3 = np.eye(3)
        Q[0:3, 0:3] = I3 * (dt ** 3 / 3.0) * self.q_acc
        Q[0:3, 4:7] = I3 * (dt ** 2 / 2.0) * self.q_acc
        Q[4:7, 0:3] = I3 * (dt ** 2 / 2.0) * self.q_acc
        Q[4:7, 4:7] = I3 * dt * self.q_acc
        
        Q[3, 3] = (dt ** 3 / 3.0) * self.q_alpha
        Q[3, 7] = (dt ** 2 / 2.0) * self.q_alpha
        Q[7, 3] = (dt ** 2 / 2.0) * self.q_alpha
        Q[7, 7] = dt * self.q_alpha

        H = np.block([np.eye(4),np.zeros((4,4))])
        
        R = np.diag([self.r_xyz, self.r_xyz, self.r_xyz, self.r_theta])
        if abs(self.ekf.x[7]) < 0.3:
            R[3, 3] = 0.5

        # 4. 预测
        self.ekf.predict(F=F, Q=Q)

        # 5. 位置跳变处理
        """
        if np.linalg.norm(car_center - self.last_pos) > 0.5:
            self.ekf.x[0:3] = car_center
            self.ekf.P[0:3, 0:3] += np.eye(3) * 50.0
        """    

        # 6. 角度对齐 (跨板时保持 theta 连续)
        theta_pred = self.ekf.x[3]
        g = self.armor_gap
        m = int(round((theta_pred - current_angle) / g))
        theta_meas = current_angle + m * g

        # 7. 观测更新
        z_obs = np.array([car_center[0], car_center[1], car_center[2], theta_meas])
        self.ekf.update(z=z_obs, H=H, R=R)

        # 8. 提取敌方完整状态
        state = np.ravel(self.ekf.x)
        center = state[0:3]
        theta = state[3]
        vel = state[4:7]
        omega = state[7]

        self.last_time = current_time
        self.last_pos = car_center

        # 9. 预测未来 & 遍历所有板
        muzzle_G = np.array(self_state.muzzle.pos) - np.array(self_state.gimbal.pos)
        
        dist = np.linalg.norm(center - muzzle_G)
        fly_time = dist / self.bullet_speed + self.system_delay

        yaw = 0.0
        pitch = 0.0
        best_score = -2.0
        future_center = center
        preds = []

        # 迭代收敛 fly_time
        for _ in range(3):
            future_center = center + vel * fly_time
            future_theta = theta + omega * fly_time

            best_score = -2.0
            best_aim_pos = None
            preds = []

            for k in range(self.num_armors):
                angle = future_theta + k * self.armor_gap
                
                # 几何推导未来装甲板位置
                future_armor_pos = future_center + np.array([
                    self.radius * math.cos(angle),
                    self.radius * math.sin(angle),
                    self.z_offset,
                ])
                preds.append(future_armor_pos)

                future_normal = np.array([math.cos(angle), math.sin(angle), 0.0])
                sight_vec = muzzle_G - future_armor_pos
                sight_norm = sight_vec / np.linalg.norm(sight_vec)
                
                score = float(np.dot(future_normal, sight_norm))
                #正对?
                if score > best_score:
                    best_score = score
                    best_aim_pos = future_armor_pos

            # 解算瞄准角
            yaw, pitch, fly_time = self.shotSolver.solve_aim(best_aim_pos, self_state)

        # 10. 数学推导我方云台角速度
        yaw_rate = 0.0
        pitch_rate = 0.0
        if dt > 1e-5:
            # 计算 yaw 变化率
            delta_yaw = yaw - self.last_yaw
            while delta_yaw > math.pi: delta_yaw -= 2 * math.pi
            while delta_yaw < -math.pi: delta_yaw += 2 * math.pi
            yaw_rate = np.clip(delta_yaw / dt, -3.0, 3.0) # 限制最大角速度防抖动

            # 计算 pitch 变化率
            delta_pitch = pitch - self.last_pitch
            while delta_pitch > math.pi: delta_pitch -= 2 * math.pi
            while delta_pitch < -math.pi: delta_pitch += 2 * math.pi
            pitch_rate = np.clip(delta_pitch / dt, -3.0, 3.0)

        # 更新历史值
        self.last_yaw = yaw
        self.last_pitch = pitch

        # 11. 火控判定
        fire = bool(best_score > 0.8)

        # 12. 发送控制指令
        solution = ShotSolution(
            yaw=yaw, pitch=pitch,
            yaw_rate=yaw_rate, pitch_rate=pitch_rate,
            fire=fire, timestamp=current_time,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        if best_armor.entity_type == EntityType.Rune:
            tt = TargetType.RUNE
        elif best_armor.entity_type == EntityType.Outpost:
            tt = TargetType.OUTPOST
        else:
            tt = TargetType.ROBOT

        pred = Prediction(
            target_type=tt,
            center=future_center,
            armors=preds,
            timestamp=current_time,
            is_tracking=True,
        )
        return [pred]