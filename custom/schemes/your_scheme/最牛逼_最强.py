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


#真_EKF使用!!! 真_EKF预测!!! 还在为预测不到板子中心而烦恼? 你需要三角耦合z 轴预测法!!!

@register_tracker("00_")
class YourTracker(Tracker):
    description = "13维KF: x/y 常加速度, z 常速度+周期高度参数(A/P/Q), theta 常角速度"
    # 状态: [x, y, z, theta, vx, vy, vz, omega, ax, ay, A, P, Q]
    #  - x, y : 常加速度模型
    #  - z    : 车体基准高度的常速度模型(无 az)
    #  - theta: 常角速度模型
    #  - A/P/Q: 各板 z 相对基准的周期函数(线性观测,无需 Jacobian)
    #           z_plate(n) = A + P·sin(freq·u) + Q·cos(freq·u), u = n·armor_gap
    #           freq: 英雄=2, 前哨=1, 其它=0(忽略 A/P/Q)

    STATE_DIM = 13

    def __init__(self):
        self.last_time = None
        self.last_pos = None
        self.first_frame = True

        self.ekf = ExtendedKalmanFilter(state_dim=self.STATE_DIM)

        # 过程噪声参数
        self.q_acc = 2.0        # x, y 轴: jerk 白噪声
        self.q_acc_z = 0.2      # z 轴: 加速度白噪声(无 az 状态)
        self.q_alpha = 50.0     # 转动: 角加速度白噪声
        self.q_param = 1e-6     # A/P/Q 慢变过程噪声

        # 观测噪声
        self.r_xyz = 0.05
        self.r_theta = 0.05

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

        
        self.last_yaw = 0.0
        self.last_pitch = 0.0

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    def _build_F(self, dt):
        """13x13 状态转移。"""
        F = np.eye(self.STATE_DIM)
        # x / y：常加速度
        F[0, 4] = dt;  F[0, 8] = 0.5 * dt * dt
        F[1, 5] = dt;  F[1, 9] = 0.5 * dt * dt
        # z：常速度
        F[2, 6] = dt
        # theta：常角速度
        F[3, 7] = dt
        # 速度由加速度驱动
        F[4, 8] = dt
        F[5, 9] = dt
        # vz / omega / ax / ay / A / P / Q 常值(单位阵对角)
        return F

    def _build_Q(self, dt):
        """13x13 过程噪声。"""
        Q = np.zeros((self.STATE_DIM, self.STATE_DIM))

        # x, y 轴: jerk 白噪声, 三元素 (p, v, a)
        q = self.q_acc
        for i in [0, 1]:
            p, v, a = i, 4 + i, 8 + i
            Q[p, p] = q * dt ** 5 / 20.0
            Q[p, v] = Q[v, p] = q * dt ** 4 / 8.0
            Q[p, a] = Q[a, p] = q * dt ** 3 / 6.0
            Q[v, v] = q * dt ** 3 / 3.0
            Q[v, a] = Q[a, v] = q * dt ** 2 / 2.0
            Q[a, a] = q * dt

        # z 轴: 加速度白噪声, 两元素 (p, v)
        qz = self.q_acc_z
        Q[2, 2] = qz * dt ** 3 / 3.0
        Q[2, 6] = Q[6, 2] = qz * dt ** 2 / 2.0
        Q[6, 6] = qz * dt

        # 转动: (theta, omega)
        qa = self.q_alpha
        Q[3, 3] = qa * dt ** 3 / 3.0
        Q[3, 7] = Q[7, 3] = qa * dt ** 2 / 2.0
        Q[7, 7] = qa * dt

        # A / P / Q: 慢变, 极小噪声
        qp = self.q_param
        Q[10, 10] = qp * dt
        Q[11, 11] = qp * dt
        Q[12, 12] = qp * dt

        return Q

    def _z_freq_of(self, entity_type):
        """各车型的高度周期频率(以 armor_gap 为单位)。
        英雄 4 板高低交替, 周期 π => freq=2
        前哨 3 板三高互异, 周期 2π => freq=1
        其它(步兵等) z 恒定 => freq=0
        """

        if entity_type == EntityType.Outpost:
            return 1
        return 2

    def _build_H(self, freq, u):
        """4x13 线性观测矩阵。
        z_obs[2] = x[2] + A + P·sin(freq·u) + Q·cos(freq·u)
        freq=0 时退化为 z_obs[2] = x[2](A/P/Q 列全 0)。
        """
        H = np.zeros((4, self.STATE_DIM))
        H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0
        if freq != 0:
            H[2, 10] = 1.0
            H[2, 11] = math.sin(freq * u)
            H[2, 12] = math.cos(freq * u)
        return H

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
        freq = self._z_freq_of(best_armor.entity_type)

        R_mat = core.algorithms.math.rpy_to_R(best_armor.rel_rpy)
        normal = R_mat[:, 0]
        car_center = np.array(best_armor.rel_pos) - normal * self.radius
        current_angle = math.atan2(normal[1], normal[0])

        # 2. 第一帧
        if self.first_frame or self.last_time is None:
            self.ekf.x = np.zeros(self.STATE_DIM)
            self.ekf.x[0:3] = car_center
            self.ekf.x[3]   = current_angle
            self.ekf.P = np.eye(self.STATE_DIM) * 10.0
            self.ekf.P[7, 7]       = 100.0
            self.ekf.P[8:10, 8:10] = np.eye(2) * 100.0     # ax, ay 初值方差
            # A / P / Q 初值不确定度(~10cm 标准差)
            self.ekf.P[10, 10] = 0.01
            self.ekf.P[11, 11] = 0.01
            self.ekf.P[12, 12] = 0.01

            self.last_time = current_time
            self.last_pos = car_center
            self.first_frame = False
            return []

        dt = current_time - self.last_time
        if dt <= 1e-5:
            return []

        # 3. 预测
        Q = self._build_Q(dt)
        F = self._build_F(dt)
        self.ekf.predict(F=F, Q=Q)

        # 4. 角度对齐
        theta_pred = self.ekf.x[3]
        delta = (current_angle - theta_pred + math.pi) % (2 * math.pi) - math.pi
        n = int(round(delta / self.armor_gap))
        theta_meas = theta_pred + delta - n * self.armor_gap

        # 5. 观测噪声 (保留原 R[3,3]=0.5 逻辑)
        R = np.diag([self.r_xyz, self.r_xyz, self.r_xyz, self.r_theta])
        if abs(self.ekf.x[7]) < 0.3:
            R[3, 3] = 0.5

        # 6. 观测更新:动态构造 H(z 行含 A/P/Q 系数)
        u_obs = n * self.armor_gap
        H = self._build_H(freq, u_obs)
        z_obs = np.array([car_center[0], car_center[1], car_center[2], theta_meas])
        self.ekf.update(z=z_obs, H=H, R=R)

        # 7. 提取状态
        state = np.ravel(self.ekf.x)
        center  = state[0:3]      # center[2] 是车体基准高度 z_center
        theta   = state[3]
        vel     = state[4:7]      # vel[2] 是 z_center 速度
        omega   = state[7]
        acc_xy  = state[8:10]     # 只有 [ax, ay], 没有 az
        A_est   = state[10]
        P_est   = state[11]
        Q_est   = state[12]

        def plate_z_offset(k):
            """第 k 块板相对 z_center 的 z 偏移。"""
            if freq == 0:
                return 0.0
            u_k = k * self.armor_gap
            return A_est + P_est * math.sin(freq * u_k) + Q_est * math.cos(freq * u_k)

        self.last_time = current_time
        self.last_pos = car_center

        # 8. 预测未来 & 遍历所有板
        muzzle_G = np.array(self_state.muzzle.pos) - np.array(self_state.gimbal.pos)

        dist = np.linalg.norm(center - muzzle_G)
        fly_time = dist / self.bullet_speed + self.system_delay

        yaw = 0.0
        pitch = 0.0
        best_score = -2.0
        future_center = center
        preds = []

        spin_mode = abs(omega) > 3.0
        for _ in range(3):
            # xy 用加速度, z 用 z_center 的常速度
            future_center = center + vel * fly_time
            future_center[0:2] += 0.5 * acc_xy * fly_time * fly_time
            future_theta = theta + omega * fly_time

            sight_vec = muzzle_G - future_center
            sight_norm = sight_vec / np.linalg.norm(sight_vec)
            sight_xy = np.array([sight_norm[0], sight_norm[1], 0.0])
            sight_xy /= np.linalg.norm(sight_xy)

            best_score = -2.0
            best_aim_pos = None
            preds = []
            for k in range(self.num_armors):
                angle = future_theta + k * self.armor_gap
                armor_pos = np.array([
                    future_center[0] + self.radius * math.cos(angle),
                    future_center[1] + self.radius * math.sin(angle),
                    future_center[2] + plate_z_offset(k),    # ★ 周期函数替代 z_offset
                ])
                preds.append(armor_pos)
                normal = np.array([math.cos(angle), math.sin(angle), 0.0])

                if spin_mode:
                    score = float(np.dot(normal, sight_xy))
                else:
                    v = muzzle_G - armor_pos; v /= np.linalg.norm(v)
                    score = float(np.dot(normal, v))
                    if score > best_score:
                        best_aim_pos = armor_pos
                if score > best_score:
                    best_score = score

            if spin_mode:
                # 用视线方向找最近的板索引,取该板的 z 偏移
                link_alpha = math.atan2(sight_xy[1], sight_xy[0])
                delta_link = (link_alpha - future_theta) % (2 * math.pi)
                k_link = int(round(delta_link / self.armor_gap)) % self.num_armors
                aim_pos = np.array([
                    future_center[0] + sight_xy[0] * self.radius,
                    future_center[1] + sight_xy[1] * self.radius,
                    future_center[2] + plate_z_offset(k_link),
                ])
            else:
                aim_pos = best_aim_pos

            yaw, pitch, fly_time = self.shotSolver.solve_aim(aim_pos, self_state)

        # 9. 我方云台角速度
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

        # 10. 火控
        fire = bool(best_score > 0.8)

        # 11. 发指令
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