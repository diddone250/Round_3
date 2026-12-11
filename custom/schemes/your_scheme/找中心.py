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


@register_tracker("12board_")
class BoardCentricTracker(Tracker):
    description = "12维EKF(CA+CT+CA_ang) + 板心观测 + 板k贪心关联，每块可见板序贯更新"
    # 状态: [cx, cy, cz, theta, vx, vy, vz, omega, ax, ay, az, alpha]
    #  - 圆心位置/速度/加速度：完整 CA
    #  - theta / omega / alpha   ：完整 CA_ang
    #  - 板心 k = center + R(theta + k*gap) * [radius, 0, z_offset]
    #  - 观测  ：每块可见板的板心位置（直接观测，不反推圆心）

    STATE_DIM = 12

    def __init__(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True

        self.ekf = ExtendedKalmanFilter(state_dim=self.STATE_DIM)

        # 过程噪声
        self.q_acc_xy = 2.0
        self.q_acc_z = 0.2
        self.q_alpha = 50.0

        # 观测噪声（板心位置）
        self.r_xyz = 0.05

        self.bullet_speed = cfg.bullet._17mm.speed
        self.system_delay = 0.1

        # 车型参数
        self.radius = 0.2
        self.armor_gap = math.pi / 2.0
        self.z_offset = 0.0
        self.num_armors = 4

        # 关联门限
        self.assoc_dist_thresh = 0.5
        self.assoc_normal_dot_thresh = 0.3

        self.last_yaw = 0.0
        self.last_pitch = 0.0
        self._is_firing = False

        self.shotSolver = tjurm_traj_solver.TjurmTrajSolver()

    def reset(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True
        self.ekf = ExtendedKalmanFilter(state_dim=self.STATE_DIM)
        self.last_yaw = 0.0
        self.last_pitch = 0.0
        self._is_firing = False

    # ------------------------------------------------------------------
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

    def _build_F(self, dt):
        F = np.eye(self.STATE_DIM)
        for p, v, a in [(0, 4, 8), (1, 5, 9), (2, 6, 10)]:
            F[p, v] = dt
            F[p, a] = 0.5 * dt * dt
            F[v, a] = dt
        F[3, 7] = dt
        F[3, 11] = 0.5 * dt * dt
        F[7, 11] = dt
        return F

    def _build_Q(self, dt):
        Q = np.zeros((self.STATE_DIM, self.STATE_DIM))

        q = self.q_acc_xy
        for p, v, a in [(0, 4, 8), (1, 5, 9)]:
            Q[p, p] = q * dt ** 5 / 20.0
            Q[p, v] = Q[v, p] = q * dt ** 4 / 8.0
            Q[p, a] = Q[a, p] = q * dt ** 3 / 6.0
            Q[v, v] = q * dt ** 3 / 3.0
            Q[v, a] = Q[a, v] = q * dt ** 2 / 2.0
            Q[a, a] = q * dt

        qz = self.q_acc_z
        Q[2, 2] = qz * dt ** 5 / 20.0
        Q[2, 6] = Q[6, 2] = qz * dt ** 4 / 8.0
        Q[2, 10] = Q[10, 2] = qz * dt ** 3 / 6.0
        Q[6, 6] = qz * dt ** 3 / 3.0
        Q[6, 10] = Q[10, 6] = qz * dt ** 2 / 2.0
        Q[10, 10] = qz * dt

        qa = self.q_alpha
        Q[3, 3] = qa * dt ** 5 / 20.0
        Q[3, 7] = Q[7, 3] = qa * dt ** 4 / 8.0
        Q[3, 11] = Q[11, 3] = qa * dt ** 3 / 6.0
        Q[7, 7] = qa * dt ** 3 / 3.0
        Q[7, 11] = Q[11, 7] = qa * dt ** 2 / 2.0
        Q[11, 11] = qa * dt

        return Q

    def _board_center(self, x, k):
        a = x[3] + k * self.armor_gap
        return np.array([
            x[0] + self.radius * math.cos(a),
            x[1] + self.radius * math.sin(a),
            x[2] + self.z_offset,
        ])

    def _board_normal(self, x, k):
        a = x[3] + k * self.armor_gap
        return np.array([math.cos(a), math.sin(a), 0.0])

    def _H_board(self, x, k):
        """板心 k 的观测雅可比 3x12（解析式，比数值雅可比快且准）"""
        a = x[3] + k * self.armor_gap
        H = np.zeros((3, self.STATE_DIM))
        H[0, 0] = 1.0
        H[0, 3] = -self.radius * math.sin(a)
        H[1, 1] = 1.0
        H[1, 3] = self.radius * math.cos(a)
        H[2, 2] = 1.0
        return H

    def _associate(self, obs_armors, x):
        """观测板 i ↔ 预测板 k，贪心互斥匹配（法向预过滤 + 位置距离最近优先）"""
        pred_centers = [self._board_center(x, k) for k in range(self.num_armors)]
        pred_normals = [self._board_normal(x, k) for k in range(self.num_armors)]

        obs_positions = []
        obs_normals = []
        for armor in obs_armors:
            R_mat = core.algorithms.math.rpy_to_R(armor.rel_rpy)
            n = R_mat[:, 0]
            nn = n / np.linalg.norm(n)
            obs_normals.append(nn)
            obs_positions.append(np.array(armor.rel_pos))

        n_obs = len(obs_positions)
        n_pred = self.num_armors

        dists = np.full((n_obs, n_pred), 1e9)
        for i in range(n_obs):
            for j in range(n_pred):
                n_dot = float(np.dot(obs_normals[i], pred_normals[j]))
                if n_dot < self.assoc_normal_dot_thresh:
                    continue
                dists[i, j] = float(np.linalg.norm(obs_positions[i] - pred_centers[j]))

        pairs = []
        used_obs = set()
        used_pred = set()
        while len(used_obs) < n_obs and len(used_pred) < n_pred:
            min_val = 1e9
            min_i, min_j = -1, -1
            for i in range(n_obs):
                if i in used_obs:
                    continue
                for j in range(n_pred):
                    if j in used_pred:
                        continue
                    if dists[i, j] < min_val:
                        min_val = dists[i, j]
                        min_i, min_j = i, j
            if min_i == -1 or min_val > self.assoc_dist_thresh:
                break
            pairs.append((min_i, min_j))
            used_obs.add(min_i)
            used_pred.add(min_j)
        return pairs

    # ------------------------------------------------------------------
    def step(self, obs: Observation, self_state: SelfState) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        current_time = obs.timestamp

        # 选最正对的板，仅用于确定车型参数
        best_armor = None
        max_point = -2.0
        for armor in obs.obs_armors:
            R_mat = core.algorithms.math.rpy_to_R(armor.rel_rpy)
            n = R_mat[:, 0]
            sight = -armor.rel_pos
            point = float(np.dot(n / np.linalg.norm(n), sight / np.linalg.norm(sight)))
            if point > max_point:
                max_point = point
                best_armor = armor
        self._set_car_params(best_armor.entity_type)

        # ---- 第一帧初始化 ----
        if self.first_frame or self.last_time is None:
            R_mat = core.algorithms.math.rpy_to_R(best_armor.rel_rpy)
            normal = R_mat[:, 0] / np.linalg.norm(R_mat[:, 0])
            theta0 = math.atan2(normal[1], normal[0])
            center0 = np.array(best_armor.rel_pos) - normal * self.radius

            self.ekf.x = np.zeros(self.STATE_DIM)
            self.ekf.x[0:3] = center0
            self.ekf.x[3] = theta0
            self.ekf.P = np.eye(self.STATE_DIM) * 10.0
            self.ekf.P[7, 7] = 100.0
            self.ekf.P[8:12, 8:12] = np.eye(4) * 100.0

            self.last_time = current_time
            self.last_pos = center0
            self.first_frame = False
            return []

        dt = current_time - self.last_time
        if dt <= 1e-5:
            return []

        # ---- 预测 ----
        F = self._build_F(dt)
        Q = self._build_Q(dt)
        self.ekf.predict(F=F, Q=Q)

        # ---- 关联 + 每块板独立序贯更新 ----
        x_pred = np.ravel(self.ekf.x).copy()
        pairs = self._associate(obs.obs_armors, x_pred)

        R_board = np.diag([self.r_xyz, self.r_xyz, self.r_xyz])
        for obs_idx, k in pairs:
            obs_pos = np.array(obs.obs_armors[obs_idx].rel_pos)
            self.ekf.update(
                z=obs_pos,
                h_func=lambda x, k=k: self._board_center(x, k),
                H_jacob=lambda x, k=k: self._H_board(x, k),
                R=R_board,
            )

        # ---- 提取状态 + 归一化/限幅 ----
        state = np.ravel(self.ekf.x)
        center = state[0:3].copy()
        theta = state[3]
        vel = state[4:7].copy()
        omega = state[7]
        acc = state[8:11].copy()
        alpha = state[11]

        theta = (theta + math.pi) % (2.0 * math.pi) - math.pi
        omega = float(np.clip(omega, -12.0, 12.0))
        alpha = float(np.clip(alpha, -200.0, 200.0))
        self.ekf.x[3] = theta
        self.ekf.x[7] = omega
        self.ekf.x[11] = alpha

        self.last_time = current_time

        # ---- 预测未来 + 选最优板 ----
        muzzle_G = np.array(self_state.muzzle.pos) - np.array(self_state.gimbal.pos)
        dist = np.linalg.norm(center - muzzle_G)
        fly_time = dist / self.bullet_speed + self.system_delay

        yaw = 0.0
        pitch = 0.0
        best_score = -2.0
        future_center = center.copy()
        preds = []

        for _ in range(3):
            future_center = center + vel * fly_time + 0.5 * acc * fly_time * fly_time
            future_theta = theta + omega * fly_time + 0.5 * alpha * fly_time * fly_time

            best_score = -2.0
            best_aim_pos = None
            preds = []

            for k in range(self.num_armors):
                angle = future_theta + k * self.armor_gap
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
                if score > best_score:
                    best_score = score
                    best_aim_pos = future_armor_pos

            yaw, pitch, fly_time = self.shotSolver.solve_aim(best_aim_pos, self_state)

        # ---- 云台角速度 ----
        yaw_rate = 0.0
        pitch_rate = 0.0
        if dt > 1e-5:
            delta_yaw = yaw - self.last_yaw
            while delta_yaw > math.pi:  delta_yaw -= 2 * math.pi
            while delta_yaw < -math.pi: delta_yaw += 2 * math.pi
            yaw_rate = float(np.clip(delta_yaw / dt, -3.0, 3.0))

            delta_pitch = pitch - self.last_pitch
            while delta_pitch > math.pi:  delta_pitch -= 2 * math.pi
            while delta_pitch < -math.pi: delta_pitch += 2 * math.pi
            pitch_rate = float(np.clip(delta_pitch / dt, -3.0, 3.0))

        self.last_yaw = yaw
        self.last_pitch = pitch

        # ---- 火控滞回 ----
        FIRE_ON, FIRE_OFF = 0.85, 0.70
        if not self._is_firing:
            if best_score > FIRE_ON:
                self._is_firing = True
        else:
            if best_score < FIRE_OFF:
                self._is_firing = False
        fire = self._is_firing

        # ---- 发送 ----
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