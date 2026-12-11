# custom/schemes/your_scheme/your_tracker.py
#这个是最新版本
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


class _PlateZEKF:
    """每块装甲板 z 方向独立 EKF。

    - Outpost: 3 组独立, 状态 [z0, z1, z2, vz0, vz1, vz2], 6 维
    - 其它车型: 对称, 2 组(偶/奇), 状态 [zA, zB, vzA, vzB], 4 维
      (Hero 高低交替: 板 0/2 一组, 1/3 一组; 步兵等各板同高, 两组自然收敛)
    """

    def __init__(self):
        self.num_groups = 0
        self.ekf = None

    def reset(self, num_groups, init_z):
        if self.ekf is None or self.num_groups != num_groups:
            self.ekf = ExtendedKalmanFilter(state_dim=2 * num_groups)
        self.num_groups = num_groups
        self.ekf.x = np.zeros(2 * num_groups)
        self.ekf.x[:num_groups] = init_z
        self.ekf.P = np.eye(2 * num_groups) * 10.0
        self.ekf.P[num_groups:, num_groups:] *= 10.0  # vz 方差放大

    def predict(self, dt, q=0.5):
        n = self.num_groups
        F = np.eye(2 * n)
        for i in range(n):
            F[i, n + i] = dt
        Q = np.zeros((2 * n, 2 * n))
        for i in range(n):
            Q[i, i]             = q * dt ** 3 / 3.0
            Q[i, n + i]         = Q[n + i, i] = q * dt ** 2 / 2.0
            Q[n + i, n + i]     = q * dt
        self.ekf.predict(F=F, Q=Q)

    def update(self, group_idx, z_meas, r=0.05):
        n = self.num_groups
        H = np.zeros((1, 2 * n))
        H[0, group_idx] = 1.0
        R = np.array([[r]])
        self.ekf.update(z=np.array([z_meas]), H=H, R=R)

    def get_zs(self):
        return self.ekf.x[:self.num_groups].copy()

    def get_vzs(self):
        return self.ekf.x[self.num_groups:].copy()


@register_tracker("00")
class YourTracker(Tracker):
    description = (
        "Split z"
    )

    STATE_DIM = 8

    def __init__(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True

        self.ekf = ExtendedKalmanFilter(state_dim=self.STATE_DIM)
        self.z_ekf = _PlateZEKF()

        # 过程噪声
        self.q_acc = 2.0        # x, y 轴 jerk 白噪声
        self.q_alpha = 50.0     # 转动角加速度白噪声
        self.q_vz = 0.5         # z 方向 vz 白噪声

        # 观测噪声
        self.r_xyz = 0.05
        self.r_theta = 0.05
        self.r_z = 0.05

        self.bullet_speed = cfg.bullet._17mm.speed
        self.system_delay = 0.1

        # 车型参数
        self.radius = 0.2
        self.armor_gap = math.pi / 2.0
        self.num_armors = 4

        self.last_yaw = 0.0
        self.last_pitch = 0.0

        self.shotSolver = tjurm_traj_solver.TjurmTrajSolver()

    def reset(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True
        self.ekf = ExtendedKalmanFilter(state_dim=self.STATE_DIM)
        self.z_ekf = _PlateZEKF()
        self.last_yaw = 0.0
        self.last_pitch = 0.0

    # ------------------------------------------------------------------
    # 8 维 (x, y, theta, vx, vy, omega, ax, ay) 模型
    # ------------------------------------------------------------------
    def _build_F(self, dt):
        F = np.eye(self.STATE_DIM)
        F[0, 3] = dt;  F[0, 6] = 0.5 * dt * dt
        F[1, 4] = dt;  F[1, 7] = 0.5 * dt * dt
        F[2, 5] = dt
        F[3, 6] = dt
        F[4, 7] = dt
        return F

    def _build_Q(self, dt):
        Q = np.zeros((self.STATE_DIM, self.STATE_DIM))
        q = self.q_acc
        for i in [0, 1]:
            p, v, a = i, 3 + i, 6 + i
            Q[p, p] = q * dt ** 5 / 20.0
            Q[p, v] = Q[v, p] = q * dt ** 4 / 8.0
            Q[p, a] = Q[a, p] = q * dt ** 3 / 6.0
            Q[v, v] = q * dt ** 3 / 3.0
            Q[v, a] = Q[a, v] = q * dt ** 2 / 2.0
            Q[a, a] = q * dt
        qa = self.q_alpha
        Q[2, 2] = qa * dt ** 3 / 3.0
        Q[2, 5] = Q[5, 2] = qa * dt ** 2 / 2.0
        Q[5, 5] = qa * dt
        return Q

    def _build_H(self):
        """3x8 线性观测: [x, y, theta]。"""
        H = np.zeros((3, self.STATE_DIM))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        return H

    def _plate_z_offset(self, k):
        """第 k 块板相对 z EKF 估计的额外修正（默认 0）。
        供你后续做车型标定、安装偏差补偿等使用。
        """
        return 0.0

    def _set_car_params(self, entity_type):
        if entity_type == EntityType.Outpost:
            self.radius = 0.275
            self.armor_gap = 2.0 * math.pi / 3.0
            self.num_armors = 3
        elif entity_type == EntityType.Hero:
            self.radius = 0.23
            self.armor_gap = math.pi / 2.0
            self.num_armors = 4
        else:
            self.radius = 0.2
            self.armor_gap = math.pi / 2.0
            self.num_armors = 4

    def _num_z_groups(self, entity_type):
        return 3 if entity_type == EntityType.Outpost else 2

    def _group_of(self, k_plate, entity_type):
        """板索引 -> z EKF 组索引。
        前哨: 每块板独立(0/1/2); 其它: 偶板/奇板两组(0/1)。
        """
        if entity_type == EntityType.Outpost:
            return k_plate % 3
        return k_plate % 2

    # ------------------------------------------------------------------
    def step(self, obs: Observation, self_state: SelfState) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        current_time = obs.timestamp

        # 1. 选最正对的板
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
        num_groups = self._num_z_groups(best_armor.entity_type)

        R_mat = core.algorithms.math.rpy_to_R(best_armor.rel_rpy)
        normal = R_mat[:, 0]
        car_center_xy = (np.array(best_armor.rel_pos) - normal * self.radius)[0:2]
        current_angle = math.atan2(normal[1], normal[0])
        z_meas = float(best_armor.rel_pos[2])

        # 2. 首帧
        if self.first_frame or self.last_time is None:
            self.ekf.x = np.zeros(self.STATE_DIM)
            self.ekf.x[0:2] = car_center_xy
            self.ekf.x[2]   = current_angle
            self.ekf.P = np.eye(self.STATE_DIM) * 10.0
            self.ekf.P[5, 5]     = 100.0
            self.ekf.P[6:8, 6:8] = np.eye(2) * 100.0

            # z EKF: 所有组初始 z 都设为当前观测
            self.z_ekf.reset(num_groups, z_meas)

            self.last_time = current_time
            self.last_pos = car_center_xy
            self.first_frame = False
            return []

        dt = current_time - self.last_time
        if dt <= 1e-5:
            return []

        # 3. xytheta 预测
        self.ekf.predict(F=self._build_F(dt), Q=self._build_Q(dt))

        # z EKF 预测 (车型切换保护)
        if self.z_ekf.num_groups != num_groups:
            self.z_ekf.reset(num_groups, z_meas)
        else:
            self.z_ekf.predict(dt, self.q_vz)

        # 4. 角度对齐
        theta_pred = self.ekf.x[2]
        delta = (current_angle - theta_pred + math.pi) % (2 * math.pi) - math.pi
        n_plate = int(round(delta / self.armor_gap))
        theta_meas = theta_pred + delta - n_plate * self.armor_gap

        # 5. 观测噪声
        R = np.diag([self.r_xyz, self.r_xyz, self.r_theta])
        if abs(self.ekf.x[5]) < 0.3:
            R[2, 2] = 0.5

        # 6. xytheta 更新
        H = self._build_H()
        z_obs = np.array([car_center_xy[0], car_center_xy[1], theta_meas])
        self.ekf.update(z=z_obs, H=H, R=R)

        # 7. 观测板索引 -> z 组索引 -> 更新对应 z
        k_obs = n_plate % self.num_armors
        group_obs = self._group_of(k_obs, best_armor.entity_type)
        self.z_ekf.update(group_obs, z_meas, self.r_z)

        # 8. 提取状态
        state = np.ravel(self.ekf.x)
        center_xy = state[0:2]
        theta     = state[2]
        vel_xy    = state[3:5]
        omega     = state[5]
        acc_xy    = state[6:8]

        plate_zs  = self.z_ekf.get_zs()   # 长度 num_groups
        plate_vzs = self.z_ekf.get_vzs()

        self.last_time = current_time
        self.last_pos = car_center_xy

        # 9. 未来预测 & 遍历所有板
        muzzle_G = np.array(self_state.muzzle.pos) - np.array(self_state.gimbal.pos)

        z_center_est = float(np.mean(plate_zs))
        dist = np.linalg.norm(
            np.array([center_xy[0], center_xy[1], z_center_est]) - muzzle_G
        )
        fly_time = dist / self.bullet_speed + self.system_delay

        yaw = 0.0
        pitch = 0.0
        best_score = -2.0
        future_center = np.array([center_xy[0], center_xy[1], z_center_est])
        preds: List[np.ndarray] = []

        plate_z_future = plate_zs.copy()
        spin_mode = abs(omega) > 3.0
        for _ in range(3):
            future_xy = center_xy + vel_xy * fly_time \
                        + 0.5 * acc_xy * fly_time * fly_time
            future_theta = theta + omega * fly_time

            # 各板 z 常速度预测
            for g in range(self.z_ekf.num_groups):
                plate_z_future[g] = plate_zs[g] + plate_vzs[g] * fly_time

            future_center = np.array([
                future_xy[0], future_xy[1], float(np.mean(plate_z_future))
            ])

            sight_vec = muzzle_G - future_center
            sight_norm = sight_vec / np.linalg.norm(sight_vec)
            sight_xy = np.array([sight_norm[0], sight_norm[1], 0.0])
            sight_xy /= np.linalg.norm(sight_xy)

            best_score = -2.0
            best_aim_pos = None
            preds = []
            for k in range(self.num_armors):
                g = self._group_of(k, best_armor.entity_type)
                angle = future_theta + k * self.armor_gap
                armor_pos = np.array([
                    future_xy[0] + self.radius * math.cos(angle),
                    future_xy[1] + self.radius * math.sin(angle),
                    plate_z_future[g] + self._plate_z_offset(k),
                ])
                preds.append(armor_pos)
                normal_v = np.array([math.cos(angle), math.sin(angle), 0.0])

                if spin_mode:
                    score = float(np.dot(normal_v, sight_xy))
                else:
                    v = muzzle_G - armor_pos
                    v /= np.linalg.norm(v)
                    score = float(np.dot(normal_v, v))
                    if score > best_score:
                        best_aim_pos = armor_pos
                if score > best_score:
                    best_score = score

            if spin_mode:
                link_alpha = math.atan2(sight_xy[1], sight_xy[0])
                delta_link = (link_alpha - future_theta) % (2 * math.pi)
                k_link = int(round(delta_link / self.armor_gap)) % self.num_armors
                g_link = self._group_of(k_link, best_armor.entity_type)
                aim_pos = np.array([
                    future_xy[0] + sight_xy[0] * self.radius,
                    future_xy[1] + sight_xy[1] * self.radius,
                    plate_z_future[g_link] + self._plate_z_offset(k_link),
                ])
            else:
                aim_pos = best_aim_pos

            yaw, pitch, fly_time = self.shotSolver.solve_aim(aim_pos, self_state)

        # 10. 云台角速度
        yaw_rate = 0.0
        pitch_rate = 0.0
        if dt > 1e-5:
            delta_yaw = yaw - self.last_yaw
            while delta_yaw > math.pi:  delta_yaw -= 2 * math.pi
            while delta_yaw < -math.pi: delta_yaw += 2 * math.pi
            yaw_rate = np.clip(delta_yaw / dt, -3.0, 3.0)

            delta_pitch = pitch - self.last_pitch
            while delta_pitch > math.pi:  delta_pitch -= 2 * math.pi
            while delta_pitch < -math.pi: delta_pitch += 2 * math.pi
            pitch_rate = np.clip(delta_pitch / dt, -3.0, 3.0)

        self.last_yaw = yaw
        self.last_pitch = pitch

        # 11. 火控
        fire = bool(best_score > 0.8)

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

        car_pred = Prediction(
            target_type=tt,
            center=future_center,
            armors=preds,
            timestamp=current_time,
            is_tracking=True,
        )
        return [car_pred]
