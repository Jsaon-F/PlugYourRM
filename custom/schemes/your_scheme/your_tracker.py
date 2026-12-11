"""单目标基线跟踪器：观测关联、短时匀速外推、瞄准并输出预测。"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from config import cfg
from core.bus import public_bus
from core.bus.dataflow import DrawText, Prediction, ShotSolution
from core.bus.messages import PublicMessages
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker
from custom.components.traj_solvers.tjurm_traj_solver import TjurmTrajSolver

_MAX_TRACK_GAP = 0.5
_MAX_TARGET_SPEED = 10.0
_VELOCITY_SMOOTHING = 0.5#速度加权信赖值
_BOARD_SWITCH_TOLERANCE = math.radians(55.0)
_MAX_BOARD_YAW_RATE = 12.0
_SPINNING_BOARD_YAW_RATE = 4.0#是否是陀螺阈值判断
_PREDICTION_ERROR_LIMIT = 0.15
_PREDICTION_WARN_STREAK = 3
_PREDICTION_WARNING_INTERVAL = 1.0
_limit_angle_ = 0.2
_EKF_POSITION_NOISE = 0.1
_EKF_VELOCITY_NOISE = 4.0
_EKF_THETA_NOISE = 0.35
_EKF_OMEGA_NOISE = 5.0
_EKF_MEASUREMENT_POSITION = 0.025
_EKF_MEASUREMENT_THETA = 0.015
_CENTER_OUTLIER_LIMIT = 0.3
_OUTPUT_LPF_ALPHA = 0.15
_OUTPUT_SWITCH_LPF_ALPHA = 0.05


@register_tracker("yours")
class YourTracker(Tracker):
    description = "单目标跟踪：最近板优先，短时匀速预测"

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()
        if self.frame not in ("G", "W"):
            raise ValueError(f"cfg.sim.frame must be 'G' or 'W', got {cfg.sim.frame!r}")
        self.traj_solver = TjurmTrajSolver(frame=self.frame)
        #----------------------------------------以下同_clear_track函数---------------------------------------- 
        self._last_entity = None
        self._last_size = None
        self._last_pos = None
        self._last_timestamp = None
        self._last_board_yaw = None
        self._board_yaw_rate = 0.0
        self._board_reference_yaw = None
        self._board_reference_timestamp = None
        self._last_predicted_board_id = None
        self._velocity = np.zeros(3, dtype=float)
        self._ekf_state = np.zeros(8, dtype=float)
        self._ekf_covariance = np.eye(8, dtype=float)
        self._ekf_initialized = False
        self._ekf_timestamp = None
        self._filtered_output_yaw = None
        self._filtered_output_pitch = None
        self._filtered_output_timestamp = None
        self._filtered_aim = None
        self._filtered_aim_rate = np.zeros(2, dtype=float)
        self._aim_timestamp = None
        self._next_prediction = None
        self._next_prediction_timestamp = None
        self._next_prediction_velocity = np.zeros(3, dtype=float)
        self._next_prediction_entity = None
        self._next_prediction_size = None
        self._prediction_error_streak = 0
        self._prediction_error_ema = None
        self._last_prediction_warning = None
########
#两个重置函数(系统功能性)
    def _clear_track(self):
        self._last_entity = None
        self._last_size = None
        self._last_pos = None
        self._last_timestamp = None
        self._last_board_yaw = None 
        self._board_yaw_rate = 0.0
        self._board_reference_yaw = None
        self._board_reference_timestamp = None
        self._last_predicted_board_id = None
        self._velocity = np.zeros(3, dtype=float)
        self._ekf_state = np.zeros(8, dtype=float)
        self._ekf_covariance = np.eye(8, dtype=float)
        self._ekf_initialized = False
        self._ekf_timestamp = None
        self._filtered_output_yaw = None
        self._filtered_output_pitch = None
        self._filtered_output_timestamp = None
        self._filtered_aim = None
        self._filtered_aim_rate = np.zeros(2, dtype=float)
        self._aim_timestamp = None
        self._next_prediction = None
        self._next_prediction_timestamp = None
        self._next_prediction_velocity = np.zeros(3, dtype=float)
        self._next_prediction_entity = None
        self._next_prediction_size = None
        self._prediction_error_streak = 0
        self._prediction_error_ema = None
        self._last_prediction_warning = None
#reset的职能大于clear_track，reset除了清除跟踪状态，还会重置弹道求解器
    def reset(self) -> None:
        self._clear_track()
        self.traj_solver.reset()
#########

    def _world_position_in_frame(self, position, self_state) -> np.ndarray:
        """Return a world-space position expressed in the tracker's frame."""
        position = np.asarray(position, dtype=float).reshape(3)
        if self.frame == "G":
            gimbal_pos = np.asarray(self_state.gimbal.pos, dtype=float).reshape(3)
            return position - gimbal_pos
        return position.copy()

    def _track_position(self, armor, entity, pos):
        """Estimate a stable target center from pos (armor.rel_pos in _select_observation)."""
        if entity is EntityType.Rune:#特1
            return pos.copy()
        #######
        yaw = float(np.asarray(armor.rel_rpy, dtype=float).reshape(3)[2])
        normal_xy = np.array([math.cos(yaw), math.sin(yaw)])
        #装甲板法向量
        #######
        if entity is EntityType.Outpost:#特2
            radius = float(cfg.outpost.radius)
        else:#一般目标
            robot = cfg.robot[EntityType.get_name(entity)]
            radius = (float(robot.length) + float(robot.width)) / 4.0

        center = pos.copy()
        center[:2] -= normal_xy * radius
        return center

    @staticmethod
    #####角半径计算(遮挡判断)下一个函数的预置方法
    def _armor_angular_radius(armor, distance):
        width = 0.230 if str(armor.armor_size).lower() == "large" else 0.135
        return math.atan2(width / 2.0, max(float(distance), 1e-6))

    #####目标列表排除被遮挡的
    def _visible_candidates(self, candidates, muzzle):
        """Suppress farther detections whose projected bearing is covered by a nearer plate."""
        visible = []
        for index, candidate in enumerate(candidates):
            pos = candidate[3]
            ray = pos - muzzle
            distance = float(np.linalg.norm(ray))
            if distance < 1e-6:
                visible.append(candidate)
                continue
            direction = ray / distance
            radius = self._armor_angular_radius(candidate[0], distance)
            occluded = False
            for other_index, other in enumerate(candidates):
                if index == other_index:
                    continue
                other_ray = other[3] - muzzle
                other_distance = float(np.linalg.norm(other_ray))
                if other_distance >= distance or other_distance < 1e-6:
                    continue
                other_direction = other_ray / other_distance
                angle = math.acos(float(np.clip(direction @ other_direction, -1.0, 1.0)))
                other_radius = self._armor_angular_radius(other[0], other_distance)
                if angle <= radius + other_radius:
                    occluded = True
                    break
            if not occluded:
                visible.append(candidate)
        return visible

#########为下一个函数返回提供打包方法
    def _pack_selection(self, item, candidates):
        """
        (armor, entity, size, pos, track_pos):
        """
        group = [
            candidate for candidate in candidates
            if candidate[1] == item[1] and candidate[2] == item[2]
        ]
        centers = np.asarray([candidate[4] for candidate in group], dtype=float)
        center = np.array([
            float(np.median(centers[:, 0])),
            float(np.median(centers[:, 1])),
            float(np.median(centers[:, 2])),
        ], dtype=float)
        return (*item, center, group)

    def _select_observation(self, observations, timestamp, self_state):
        """选择当前最可能属于正在跟踪目标的装甲板观测。

        先剔除无效位置和被遮挡的候选；若上一帧目标仍在有效跟踪时间内，
        优先选择与预测位置、目标类型和装甲板尺寸匹配的候选，并尽量保持
        同一块装甲板。否则选择距离枪口最近的可见候选。返回候选及其分组信息。
        """
        candidates = []
        for armor in observations:
            pos = np.asarray(armor.rel_pos, dtype=float).reshape(3)
            if not np.all(np.isfinite(pos)):
                continue
            entity = EntityType.coerce(armor.entity_type)
            track_pos = self._track_position(armor, entity, pos)
            candidates.append((armor, entity, str(armor.armor_size), pos, track_pos))

        if not candidates:
            return None

        camera_pos = self._world_position_in_frame(self_state.camera.pos, self_state)
        candidates = self._visible_candidates(candidates, camera_pos)

        dt = (timestamp - self._last_timestamp
              if self._last_timestamp is not None else None)
        if (self._last_pos is not None and dt is not None
                and 0.0 <= dt <= _MAX_TRACK_GAP):
            matches = [
                item for item in candidates
                if item[1] == self._last_entity and item[2] == self._last_size
            ]
            if matches:
                expected = self._last_pos + self._velocity * dt
                gate = max(0.18, _MAX_TARGET_SPEED * dt + 0.08)
                matches = [item for item in matches
                           if np.linalg.norm(item[4] - expected) <= gate]
                if matches and self._last_board_yaw is not None:
                    expected_yaw = self._last_board_yaw + self._board_yaw_rate * dt
                    same_board = [
                        item for item in matches
                        if abs(math.atan2(
                            math.sin(float(item[0].rel_rpy[2]) - expected_yaw),
                            math.cos(float(item[0].rel_rpy[2]) - expected_yaw),
                        )) <= _BOARD_SWITCH_TOLERANCE
                    ]
                    if same_board:
                        matches = same_board
                if matches:
                    closest = min(matches, key=lambda item: np.linalg.norm(item[4] - expected))
                    return self._pack_selection(closest, candidates)

        muzzle = self._world_position_in_frame(self_state.muzzle.pos, self_state)
        closest = min(candidates, key=lambda item: np.linalg.norm(item[3] - muzzle))
        return self._pack_selection(closest, candidates)
#########
    def _update_motion(self, entity, size, center_measurement, timestamp, board_yaw=None):
        same_target = (entity == self._last_entity and size == self._last_size)
        if (timestamp <= self._ekf_timestamp
                if self._ekf_timestamp is not None else False):
            return self._velocity.copy()
        if not same_target:
            self._ekf_initialized = False

        measurement = np.asarray(center_measurement, dtype=float).reshape(3)
        theta = (float(board_yaw) if board_yaw is not None
                 else float(self._ekf_state[6]))
        accepted_measurement = True
        if not np.all(np.isfinite(measurement)) or not math.isfinite(theta):
            return self._velocity.copy()

        dt = (timestamp - self._ekf_timestamp
              if self._ekf_timestamp is not None else 0.0)
        if not self._ekf_initialized:
            self._ekf_state = np.array([
                measurement[0], 0.0,
                measurement[1], 0.0,
                measurement[2], 0.0,
                theta, 0.0,
            ], dtype=float)
            self._ekf_covariance = np.diag([
                _EKF_POSITION_NOISE ** 2, _EKF_VELOCITY_NOISE ** 2,
                _EKF_POSITION_NOISE ** 2, _EKF_VELOCITY_NOISE ** 2,
                _EKF_POSITION_NOISE ** 2, _EKF_VELOCITY_NOISE ** 2,
                _EKF_THETA_NOISE ** 2, _EKF_OMEGA_NOISE ** 2,
            ])
            self._ekf_initialized = True
            self._ekf_timestamp = timestamp
        else:
            if dt <= 0.0 or dt > _MAX_TRACK_GAP:
                state = self._ekf_state.copy()
                omega = float(state[7])
                self._ekf_state = np.array([
                    state[0] + state[1] * max(dt, 0.0),
                    state[1],
                    state[2] + state[3] * max(dt, 0.0),
                    state[3],
                    state[4] + state[5] * max(dt, 0.0),
                    state[5],
                    math.atan2(
                        math.sin(state[6] + omega * max(dt, 0.0)),
                        math.cos(state[6] + omega * max(dt, 0.0)),
                    ),
                    omega,
                ], dtype=float)
                self._ekf_timestamp = timestamp
                accepted_measurement = False
            else:
                state = self._ekf_state.copy()
                predicted = np.array([
                    state[0] + state[1] * dt,
                    state[1],
                    state[2] + state[3] * dt,
                    state[3],
                    state[4] + state[5] * dt,
                    state[5],
                    math.atan2(
                        math.sin(state[6] + state[7] * dt),
                        math.cos(state[6] + state[7] * dt),
                    ),
                    state[7],
                ], dtype=float)
                jacobian = np.eye(8, dtype=float)
                jacobian[0, 1] = dt
                jacobian[2, 3] = dt
                jacobian[4, 5] = dt
                jacobian[6, 7] = dt
                process_noise = np.diag([
                    (_EKF_POSITION_NOISE * dt) ** 2,
                    (_EKF_VELOCITY_NOISE * dt) ** 2,
                    (_EKF_POSITION_NOISE * dt) ** 2,
                    (_EKF_VELOCITY_NOISE * dt) ** 2,
                    (_EKF_POSITION_NOISE * dt) ** 2,
                    (_EKF_VELOCITY_NOISE * dt) ** 2,
                    (_EKF_THETA_NOISE * dt) ** 2,
                    (_EKF_OMEGA_NOISE * dt) ** 2,
                ])
                covariance = (
                    jacobian @ self._ekf_covariance @ jacobian.T
                    + process_noise
                )
                predicted_center_xy = np.array([
                    predicted[0], predicted[2],
                ], dtype=float)
                center_jump = float(np.linalg.norm(
                    measurement[:2] - predicted_center_xy))
                if center_jump > _CENTER_OUTLIER_LIMIT:
                    accepted_measurement = False
                    self._ekf_state = predicted
                    self._ekf_covariance = covariance
                    self._ekf_timestamp = timestamp
                else:
                    observation = np.zeros((4, 8), dtype=float)
                    observation[0, 0] = 1.0
                    observation[1, 2] = 1.0
                    observation[2, 4] = 1.0
                    observation[3, 6] = 1.0
                    measurement_noise = np.diag([
                        _EKF_MEASUREMENT_POSITION ** 2,
                        _EKF_MEASUREMENT_POSITION ** 2,
                        _EKF_MEASUREMENT_POSITION ** 2,
                        _EKF_MEASUREMENT_THETA ** 2,
                    ])
                    innovation = np.array([
                        measurement[0], measurement[1], measurement[2],
                        theta,
                    ], dtype=float) - observation @ predicted
                    innovation[3] = math.atan2(
                        math.sin(innovation[3]),
                        math.cos(innovation[3]),
                    )
                    innovation_covariance = (
                        observation @ covariance @ observation.T + measurement_noise
                    )
                    gain = np.linalg.solve(
                        innovation_covariance,
                        (covariance @ observation.T).T,
                    ).T
                    self._ekf_state = predicted + gain @ innovation
                    self._ekf_state[6] = math.atan2(
                        math.sin(self._ekf_state[6]),
                        math.cos(self._ekf_state[6]),
                    )
                    omega = float(self._ekf_state[7])
                    if abs(omega) > _MAX_BOARD_YAW_RATE:
                        self._ekf_state[7] = math.copysign(
                            _MAX_BOARD_YAW_RATE, omega)
                    identity = np.eye(8, dtype=float)
                    residual = identity - gain @ observation
                    self._ekf_covariance = (
                        residual @ covariance @ residual.T
                        + gain @ measurement_noise @ gain.T
                    )
                    self._ekf_timestamp = timestamp

        velocity = np.array([
            self._ekf_state[1],
            self._ekf_state[3],
            self._ekf_state[5],
        ], dtype=float)
        speed = float(np.linalg.norm(velocity))
        if speed > _MAX_TARGET_SPEED:
            velocity *= _MAX_TARGET_SPEED / speed
            self._ekf_state[1] = velocity[0]
            self._ekf_state[3] = velocity[1]
            self._ekf_state[5] = velocity[2]

        self._velocity = velocity
        self._board_yaw_rate = float(self._ekf_state[7])
        self._last_entity = entity
        self._last_size = size
        if accepted_measurement:
            self._last_pos = measurement.copy()
        else:
            self._last_pos = np.array([
                self._ekf_state[0],
                self._ekf_state[2],
                self._ekf_state[4],
            ], dtype=float)
        self._last_timestamp = timestamp
        self._last_board_yaw = float(self._ekf_state[6])
        return velocity

    def _aim_rates(self, point, velocity, self_state):
        muzzle = self._world_position_in_frame(self_state.muzzle.pos, self_state)
        delta = np.asarray(point, dtype=float) - muzzle
        target_velocity = np.asarray(velocity, dtype=float).reshape(3)
        muzzle_velocity = self._muzzle_velocity(self_state)
        relative_velocity = target_velocity - muzzle_velocity

        horizontal_sq = float(delta[0] ** 2 + delta[1] ** 2)
        horizontal = math.sqrt(horizontal_sq)
        distance_sq = horizontal_sq + float(delta[2] ** 2)
        if horizontal_sq < 1e-9 or distance_sq < 1e-9:
            return 0.0, 0.0

        yaw_rate = ((delta[0] * relative_velocity[1]
                     - delta[1] * relative_velocity[0]) / horizontal_sq)
        horizontal_rate = (delta[0] * relative_velocity[0]
                           + delta[1] * relative_velocity[1]) / horizontal
        pitch_rate = ((horizontal * relative_velocity[2]
                       - delta[2] * horizontal_rate) / distance_sq)
        return float(yaw_rate), float(pitch_rate)

    def _muzzle_velocity(self, self_state):
        velocity = np.asarray(self_state.muzzle.vel, dtype=float).reshape(3)
        if self.frame == "G":
            velocity = velocity - np.asarray(self_state.gimbal.vel, dtype=float).reshape(3)
        return velocity

    def _initial_fly_time(self, point, target_velocity, self_state, bullet_speed):
        """Estimate flight time using the current range trend before ballistic solve."""
        muzzle = self._world_position_in_frame(self_state.muzzle.pos, self_state)
        delta = np.asarray(point, dtype=float) - muzzle
        distance = float(np.linalg.norm(delta))
        if distance < 1e-6:
            return 0.0
        radial_speed = float(
            delta @ (np.asarray(target_velocity, dtype=float).reshape(3)
                     - self._muzzle_velocity(self_state))
        ) / distance
        effective_speed = max(float(bullet_speed) - radial_speed,
                              float(bullet_speed) * 0.25)
        return distance / effective_speed

    def _smooth_aim(self, yaw, pitch, yaw_rate, pitch_rate, timestamp,
                    self_state, alpha_override=None):
        alpha = (float(np.clip(cfg.sim.aim.angle_lpf_alpha, 0.0, 1.0))
                 if alpha_override is None
                 else float(np.clip(alpha_override, 0.0, 1.0)))
        gimbal_rpy = np.asarray(self_state.gimbal.rpy, dtype=float).reshape(3)
        current = np.array([gimbal_rpy[2], -gimbal_rpy[1]], dtype=float)

        if self._filtered_aim is None or (
                self._aim_timestamp is not None and timestamp < self._aim_timestamp):
            self._filtered_aim = current
            self._filtered_aim_rate = np.zeros(2, dtype=float)
            self._aim_timestamp = timestamp - 1e-9

        if timestamp > self._aim_timestamp:
            yaw_delta = math.atan2(
                math.sin(yaw - self._filtered_aim[0]),
                math.cos(yaw - self._filtered_aim[0]),
            )
            self._filtered_aim[0] = math.atan2(
                math.sin(self._filtered_aim[0] + alpha * yaw_delta),
                math.cos(self._filtered_aim[0] + alpha * yaw_delta),
            )
            self._filtered_aim[1] += alpha * (pitch - self._filtered_aim[1])
            measured_rates = np.array([yaw_rate, pitch_rate], dtype=float)
            self._filtered_aim_rate += alpha * (measured_rates - self._filtered_aim_rate)
            self._aim_timestamp = timestamp

        return (float(self._filtered_aim[0]), float(self._filtered_aim[1]),
                float(self._filtered_aim_rate[0]), float(self._filtered_aim_rate[1]))

    def _aim(self, point, self_state):
        muzzle = self._world_position_in_frame(self_state.muzzle.pos, self_state)
        delta = np.asarray(point, dtype=float) - muzzle
        horizontal = math.hypot(float(delta[0]), float(delta[1]))
        if horizontal < 1e-6:
            return None
        return (math.atan2(float(delta[1]), float(delta[0])),
                math.atan2(float(delta[2]), horizontal))

    def _smooth_absolute_output(self, yaw, pitch, timestamp,
                                predicted_board_id):
        board_switched = (
            predicted_board_id is not None
            and self._last_predicted_board_id is not None
            and predicted_board_id != self._last_predicted_board_id
        )
        alpha = (_OUTPUT_SWITCH_LPF_ALPHA if board_switched
                 else _OUTPUT_LPF_ALPHA)

        if (self._filtered_output_yaw is None
                or self._filtered_output_pitch is None
                or (self._filtered_output_timestamp is not None
                    and timestamp < self._filtered_output_timestamp)):
            self._filtered_output_yaw = float(yaw)
            self._filtered_output_pitch = float(pitch)
            self._filtered_output_timestamp = timestamp
            return float(yaw), float(pitch)

        yaw_delta = math.atan2(
            math.sin(yaw - self._filtered_output_yaw),
            math.cos(yaw - self._filtered_output_yaw),
        )
        filtered_yaw = math.atan2(
            math.sin(self._filtered_output_yaw + alpha * yaw_delta),
            math.cos(self._filtered_output_yaw + alpha * yaw_delta),
        )
        filtered_pitch = (
            self._filtered_output_pitch
            + alpha * (pitch - self._filtered_output_pitch)
        )
        self._filtered_output_yaw = float(filtered_yaw)
        self._filtered_output_pitch = float(filtered_pitch)
        self._filtered_output_timestamp = timestamp
        return float(filtered_yaw), float(filtered_pitch)

    def _supervise_prediction(self, entity, size, pos, timestamp): 
        """Compare the previous one-step prediction with the next observation."""
        if (self._next_prediction is None
                or entity != self._next_prediction_entity
                or size != self._next_prediction_size
                or self._next_prediction_timestamp is None
                or timestamp < self._next_prediction_timestamp):
            self._prediction_error_streak = 0
            self._prediction_error_ema = None
            return

        elapsed = timestamp - self._next_prediction_timestamp
        expected = (
            self._next_prediction
            + self._next_prediction_velocity * elapsed
        )
        error = float(np.linalg.norm(pos - expected))
        if not np.isfinite(error):
            self._prediction_error_streak = 0
            self._prediction_error_ema = None
            return

        if self._prediction_error_ema is None:
            self._prediction_error_ema = error
        else:
            self._prediction_error_ema = (
                _VELOCITY_SMOOTHING * error
                + (1.0 - _VELOCITY_SMOOTHING) * self._prediction_error_ema
            )
        self._prediction_error_streak = (
            self._prediction_error_streak + 1
            if error > _PREDICTION_ERROR_LIMIT else 0
        )
        public_bus().publish(
            PublicMessages.DEBUG_PLOT,
            {
                "prediction_error": error,
                "prediction_error_ema": self._prediction_error_ema,
            },
        )
        if (self._prediction_error_streak >= _PREDICTION_WARN_STREAK
                and (self._last_prediction_warning is None
                     or timestamp - self._last_prediction_warning
                     >= _PREDICTION_WARNING_INTERVAL)):
            public_bus().publish(
                PublicMessages.DEBUG_TEXT,
                DrawText(
                    text=(
                        f"预瞄误差持续偏大: {self._prediction_error_ema:.3f} m；"
                        "建议缩短预测步长或重新估计速度"
                    ),
                    color=(255, 180, 0),
                    view="info",
                ),
            )
            self._last_prediction_warning = timestamp

    def _schedule_prediction(self, entity, size, pos, velocity,
                             timestamp, previous_timestamp):
        if previous_timestamp is None:
            dt = 1.0 / max(float(cfg.sim.sensor_fps), 1.0)
        else:
            dt = timestamp - previous_timestamp
            if not 0.0 < dt <= _MAX_TRACK_GAP:
                dt = 1.0 / max(float(cfg.sim.sensor_fps), 1.0)
        self._next_prediction = pos + velocity * dt
        self._next_prediction_timestamp = timestamp + dt
        self._next_prediction_velocity = velocity.copy()
        self._next_prediction_entity = entity
        self._next_prediction_size = size

    def _target_radius(self, entity):
        if entity is EntityType.Outpost:
            return float(cfg.outpost.radius)
        robot = cfg.robot[EntityType.get_name(entity)]
        return (float(robot.length) + float(robot.width)) / 4.0

    def _board_count(self, entity):
        if entity is EntityType.Outpost:
            return max(1, int(cfg.outpost.armor_count))
        return max(1, int(cfg.robot[EntityType.get_name(entity)].armor_count))

    def _board_slot(self, yaw, entity):
        count = self._board_count(entity)
        if self._board_reference_yaw is None:
            self._board_reference_yaw = yaw
        step = 2.0 * math.pi / count
        offset = math.atan2(
            math.sin(yaw - self._board_reference_yaw),
            math.cos(yaw - self._board_reference_yaw),
        )
        return int(round(offset / step)) % count

    def _update_board_reference(self, entity, group, timestamp):
        if entity is EntityType.Rune or not group:
            return
        if self._board_reference_yaw is None:
            self._board_reference_yaw = float(group[0][0].rel_rpy[2])
            self._board_reference_timestamp = timestamp
            return
        if self._board_reference_timestamp is not None:
            dt = timestamp - self._board_reference_timestamp
            if 0.0 < dt <= _MAX_TRACK_GAP:
                self._board_reference_yaw += self._board_yaw_rate * dt
        self._board_reference_timestamp = timestamp

    def _predict_spin_hit_point(self, center, entity, total_time,
                                self_state):
        """Choose the predicted armor from a filtered vehicle center only."""
        if entity is EntityType.Rune:
            return center.copy(), None

        omega = float(self._ekf_state[7])
        theta = float(self._ekf_state[6])
        future_theta = theta + omega * total_time
        future_center = (
            np.asarray(center, dtype=float).copy()
            + self._velocity * total_time
        )
        radius = self._target_radius(entity)
        count = self._board_count(entity)
        camera = self._world_position_in_frame(self_state.camera.pos, self_state)
        best = None

        for board_id in range(count):
            board_yaw = future_theta + board_id * 2.0 * math.pi / count
            predicted = np.asarray(future_center, dtype=float).copy()
            predicted[:2] += radius * np.array([
                math.cos(board_yaw),
                math.sin(board_yaw),
            ])
            ray = camera - predicted
            distance = float(np.linalg.norm(ray))
            if distance < 1e-6:
                continue
            normal = np.array([
                math.cos(board_yaw),
                math.sin(board_yaw),
                0.0,
            ])
            facing = float(np.clip(normal @ (ray / distance), -1.0, 1.0))
            if best is None or facing > best[0]:
                best = (facing, predicted, board_id)
        if best is None:
            return future_center, None
        return best[1], best[2]

    def _hold_control(self, timestamp, self_state):
        gimbal_rpy = np.asarray(self_state.gimbal.rpy, dtype=float).reshape(3)
        public_bus().publish(
            PublicMessages.CONTROL,
            ShotSolution(
                yaw=float(gimbal_rpy[2]),
                pitch=float(-gimbal_rpy[1]),
                fire=False,
                timestamp=timestamp,
            ),
        )

    def step(self, obs, self_state) -> List[Prediction]:
        if obs is None:
            self._clear_track()
            self._hold_control(0.0, self_state)#观测为空时，清除跟踪状态并保持当前控制状态
            return []

        timestamp = float(obs.timestamp)
        selected = self._select_observation(obs.obs_armors, timestamp, self_state)
        if selected is None:                    #选择观测为空时，清除跟踪状态并保持当前控制状态
            self._clear_track()                 #选择观测是用_select_observation函数选择的(优先跟踪上一帧的目标，没有则选择离枪口最近的目标)
            self._hold_control(timestamp, self_state)
            return []

        armor, entity, size, pos, _, target_center, board_group = selected
        previous_timestamp = self._last_timestamp
        self._supervise_prediction(entity, size, target_center, timestamp)
        board_yaw = (None if entity is EntityType.Rune
                 else float(np.asarray(armor.rel_rpy, dtype=float).reshape(3)[2]))
        velocity = self._update_motion(entity, size, target_center, timestamp, board_yaw)
        filtered_center = np.array([
            self._ekf_state[0],
            self._ekf_state[2],
            self._ekf_state[4],
        ], dtype=float)
        self._schedule_prediction(
            entity, size, filtered_center, velocity, timestamp, previous_timestamp)
        self._update_board_reference(entity, board_group, timestamp)

        target_type = (
            TargetType.RUNE if entity is EntityType.Rune
            else TargetType.OUTPOST if entity is EntityType.Outpost
            else TargetType.ROBOT
        )
        fire_delay = float(cfg.sim.bullet.fire_delay)
        bullet_speed = float(cfg.bullet._17mm.speed)
        spinning = (entity is not EntityType.Rune
                    and abs(self._board_yaw_rate) >= _SPINNING_BOARD_YAW_RATE)
        aim_origin = pos.copy()
        fly_time = self._initial_fly_time(
            aim_origin, velocity, self_state, bullet_speed)
        predicted_board_id = None

        yaw = pitch = None
        future_pos = aim_origin.copy()
        for _ in range(5):
            lead_time = fly_time + fire_delay
            if spinning:
                future_pos, predicted_board_id = self._predict_spin_hit_point(
                    filtered_center, entity, lead_time, self_state)
            else:
                future_pos = aim_origin + velocity * lead_time
            solution = self.traj_solver.solve_aim(future_pos, self_state)
            if solution is None:
                break
            yaw, pitch, updated_fly_time = solution
            if abs(updated_fly_time - fly_time) < 1e-4:
                fly_time = updated_fly_time
                break
            fly_time = updated_fly_time

        lead_time = fly_time + fire_delay
        if spinning:
            future_pos, predicted_board_id = self._predict_spin_hit_point(
                filtered_center, entity, lead_time, self_state)
        else:
            future_pos = aim_origin + velocity * lead_time
        if yaw is None or pitch is None:
            aim = self._aim(future_pos, self_state)
            if aim is None:
                self._hold_control(timestamp, self_state)
                return []
            yaw, pitch = aim

        prediction = Prediction(
            target_type=target_type,
            center=future_pos.copy(),
            armors=[future_pos.copy()],
            timestamp=timestamp,
            is_tracking=True,
        )
        is_rune = entity is EntityType.Rune
        yaw_rate, pitch_rate = self._aim_rates(
            future_pos, velocity, self_state)
        yaw, pitch = self._smooth_absolute_output(
            yaw, pitch, timestamp, predicted_board_id)
        self._last_predicted_board_id = predicted_board_id
        public_bus().publish(
            PublicMessages.CONTROL,
            ShotSolution(
                yaw=float(yaw),
                pitch=float(pitch),
                yaw_rate=yaw_rate,
                pitch_rate=pitch_rate,
                fire=bool(not is_rune or armor.lit),
                fire_mode="auto",
                cooldown=float(cfg.sim.aim.rune_cooldown) if is_rune else 0.0,
                timestamp=timestamp,
            ),
        )
        return [prediction]
