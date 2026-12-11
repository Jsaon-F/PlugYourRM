# custom/schemes/your_scheme/your_pose_solver.py
"""你的位姿解算：一帧检测进，一帧观测出。

契约（core/interfaces/pose_solver.py）：
    输入     DetectionFrame + SelfState
    输出     Observation，每块看到的板一条 ArmorObservation

单板 PnP 在 custom/components/armor_solvers/，用它、换掉它、不用它都行。
坐标系约定：docs/coordinate_systems.md
"""
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.algorithms.filters.kalman import KalmanFilter
from core.algorithms.math.transform import (
    R_to_rpy,
    abs_camera_to_gimbal,
    gimbal_to_world,
    rpy_to_R,
)
from core.bus.dataflow import ArmorObservation, Observation
from core.entities.property.entity_types import EntityType
from core.interfaces.pose_solver import PoseSolver, register_pose_solver
from custom.components.armor_solvers import get_solver

_POSE_TRACK_GAP = 0.5
_POSITION_ACCEL_NOISE = 8.0 #对方加速度的提前应对
_YAW_ACCEL_NOISE = 20.0 #信不信世界情况
_POSITION_MEASUREMENT_STD = 0.02 #如果比较大就意味着相机的位姿不准，滤波器会更依赖预测而不是观测
_YAW_MEASUREMENT_STD = 3 #目标旋转时相机信任度


@register_pose_solver("SOLVER")
class YourPoseSolver(PoseSolver):
    description = "My answer"

    def __init__(self):
        self.armor_solver = get_solver(cfg.sim.pnp_method)
        self._pose_tracks = []

    def reset(self) -> None:
        self._pose_tracks.clear()

    @staticmethod
    def _pose_filter():
        covariance = np.diag([
            _POSITION_MEASUREMENT_STD ** 2,
            _POSITION_MEASUREMENT_STD ** 2,
            _POSITION_MEASUREMENT_STD ** 2,
            1.5, 1.5, 1.5,
            _YAW_MEASUREMENT_STD ** 2, 6.0,
        ])
        return KalmanFilter(x0=np.zeros(8), P0=covariance)

    @staticmethod
    def _pose_matrices(dt):
        transition = np.eye(8)
        for axis in range(3):
            transition[axis, axis + 3] = dt
        transition[6, 7] = dt

        process = np.zeros((8, 8), dtype=float)
        for position, velocity, acceleration_noise in (
            (0, 3, _POSITION_ACCEL_NOISE),
            (1, 4, _POSITION_ACCEL_NOISE),
            (2, 5, _POSITION_ACCEL_NOISE),
            (6, 7, _YAW_ACCEL_NOISE)):
            variance = acceleration_noise ** 2
            process[position, position] = variance * dt ** 4 / 4.0
            process[position, velocity] = variance * dt ** 3 / 2.0
            process[velocity, position] = variance * dt ** 3 / 2.0
            process[velocity, velocity] = variance * dt ** 2
        return transition, process

    @staticmethod
    def _measurement_matrix():
        measurement = np.zeros((4, 8), dtype=float)
        measurement[0, 0] = measurement[1, 1] = measurement[2, 2] = 1.0
        measurement[3, 6] = 1.0
        return measurement

    @staticmethod
    def _wrap_angle(angle):
        return math.atan2(math.sin(float(angle)), math.cos(float(angle)))

    def _filtered_observations(self, observations, timestamp):
        if self._pose_tracks and timestamp < min(track["timestamp"] for track in self._pose_tracks):
            self._pose_tracks.clear()

        measurement_matrix = self._measurement_matrix()
        measurement_noise = np.diag([
            _POSITION_MEASUREMENT_STD ** 2,
            _POSITION_MEASUREMENT_STD ** 2,
            _POSITION_MEASUREMENT_STD ** 2,
            _YAW_MEASUREMENT_STD ** 2,
        ])
        used_tracks = set()
        filtered = []

        for armor in observations:
            position = np.asarray(armor.rel_pos, dtype=float).reshape(3)
            rpy = np.asarray(armor.rel_rpy, dtype=float).reshape(3)
            entity = EntityType.coerce(armor.entity_type)
            size = str(armor.armor_size)
            yaw = float(rpy[2])

            best_track = None
            best_cost = float("inf")
            for track in self._pose_tracks:
                if id(track) in used_tracks or track["entity"] != entity or track["size"] != size:
                    continue
                dt = timestamp - track["timestamp"]
                if dt < 0.0 or dt > _POSE_TRACK_GAP:
                    continue
                transition, _ = self._pose_matrices(dt)
                predicted = transition @ track["filter"].x
                distance = float(np.linalg.norm(position - predicted[:3]))
                if distance > max(0.5, 10.0 * dt + 0.15):
                    continue
                yaw_error = abs(self._wrap_angle(yaw - predicted[6]))
                if entity is not EntityType.Rune and yaw_error > math.radians(70.0):
                    continue
                cost = distance + (0.2 * yaw_error if entity is not EntityType.Rune else 0.0)
                if cost < best_cost:
                    best_track, best_cost = track, cost

            if best_track is None:
                pose_filter = self._pose_filter()
                pose_filter.x[:3] = position
                pose_filter.x[6] = yaw
                best_track = {
                    "entity": entity,
                    "size": size,
                    "timestamp": timestamp,
                    "filter": pose_filter,
                }
                self._pose_tracks.append(best_track)
            else:
                used_tracks.add(id(best_track))
                dt = timestamp - best_track["timestamp"]
                if dt > 0.0:
                    transition, process = self._pose_matrices(dt)
                    best_track["filter"].predict(transition, process)
                    measurement = np.concatenate([position, [yaw]])

                    def angle_residual(observed, predicted):
                        residual = observed - predicted
                        residual[3] = self._wrap_angle(residual[3])
                        return residual

                    best_track["filter"].update(
                        measurement,
                        measurement_matrix,
                        measurement_noise,
                        z_sub_func=angle_residual,
                    )
                    best_track["timestamp"] = timestamp

            used_tracks.add(id(best_track))
            state = best_track["filter"].x
            filtered_rpy = rpy.copy()
            filtered_rpy[2] = self._wrap_angle(state[6])
            filtered.append(ArmorObservation(
                entity_type=entity,
                rel_pos=state[:3].copy(),
                rel_rpy=filtered_rpy,
                armor_size=armor.armor_size,
                image_points_2d=armor.image_points_2d,
                lit=armor.lit,
            ))

        self._pose_tracks = [
            track for track in self._pose_tracks
            if timestamp - track["timestamp"] <= _POSE_TRACK_GAP
        ]
        return filtered

    def _pnp_observation(self, detection, self_state):
        """解算一块装甲板，并按项目契约转换到 G 或 W 系。"""
        try:
            entity_type = EntityType.coerce(detection.entity_type)
            image_points = np.asarray(detection.image_points_2d, dtype=float).reshape(4, 2)
            camera_k = np.asarray(self_state.camera.K, dtype=float).reshape(3, 3)
            camera_rpy = np.asarray(self_state.camera.rpy, dtype=float).reshape(3)
            camera_pos = np.asarray(self_state.camera.pos, dtype=float).reshape(3)
            gimbal_pos = np.asarray(self_state.gimbal.pos, dtype=float).reshape(3)
        except (AttributeError, TypeError, ValueError):
            return None

        if not np.all(np.isfinite(image_points)) or not np.all(np.isfinite(camera_k)):
            return None

        armor_size = str(detection.armor_size)
        mount_pitch_deg = (cfg.outpost.armor_tilt if entity_type is EntityType.Outpost
                           else cfg.robot.armor_tilt)
        result = self.armor_solver.estimate(
            camera_k=camera_k,
            armor_size=armor_size,
            image_points_2d=image_points,
            rot_camera_to_abs_camera=rpy_to_R(camera_rpy),
            mount_pitch=math.radians(float(mount_pitch_deg)),
        )
        if result is None or result[0] is None or result[1] is None:
            return None

        pos_camera, rpy_abs = result
        pos_camera = np.asarray(pos_camera, dtype=float).reshape(3)
        rotation_abs = rpy_to_R(np.asarray(rpy_abs, dtype=float).reshape(3))
        camera_pos_gimbal = camera_pos - gimbal_pos
        rel_pos, rotation_abs = abs_camera_to_gimbal(
            pos_camera, rotation_abs, camera_pos_gimbal=camera_pos_gimbal)

        frame = str(cfg.sim.frame).upper()
        if frame == "W":
            rel_pos, rotation_abs = gimbal_to_world(
                rel_pos, rotation_abs, gimbal_pos_world=gimbal_pos)
        elif frame != "G":
            raise ValueError(f"cfg.sim.frame must be 'G' or 'W', got {cfg.sim.frame!r}")

        if not np.all(np.isfinite(rel_pos)) or not np.all(np.isfinite(rotation_abs)):
            return None

        return ArmorObservation(
            entity_type=entity_type,
            rel_pos=rel_pos,
            rel_rpy=R_to_rpy(rotation_abs),
            armor_size=armor_size,
            image_points_2d=image_points,
            lit=bool(detection.lit),
        )

    def solve_one(self, detection, self_state):
        """圆靶使用传感器给出的世界系靶心，其余检测执行单板 PnP。"""
        try:
            entity_type = EntityType.coerce(detection.entity_type)
        except (AttributeError, TypeError, ValueError):
            return None

        if entity_type is EntityType.Rune:
            if detection.center is None:
                return None
            center = np.asarray(detection.center, dtype=float).reshape(3)
            gimbal_pos = np.asarray(self_state.gimbal.pos, dtype=float).reshape(3)
            frame = str(cfg.sim.frame).upper()
            if frame == "G":
                center = center - gimbal_pos
            elif frame != "W":
                raise ValueError(f"cfg.sim.frame must be 'G' or 'W', got {cfg.sim.frame!r}")
            return ArmorObservation(
                entity_type=entity_type,
                rel_pos=center,
                rel_rpy=np.zeros(3),
                armor_size=str(detection.armor_size),
                image_points_2d=np.asarray(detection.image_points_2d, dtype=float),
                lit=bool(detection.lit),
            )

        return self._pnp_observation(detection, self_state)

    def solve(self, frame, self_state) -> Observation:
        armor_observations = []
        for detection in frame.detections:
            armor_observation = self.solve_one(detection, self_state)
            if armor_observation is not None:
                armor_observations.append(armor_observation)

        timestamp = float(frame.timestamp)
        filtered = self._filtered_observations(armor_observations, timestamp)
        return Observation(filtered, timestamp)
