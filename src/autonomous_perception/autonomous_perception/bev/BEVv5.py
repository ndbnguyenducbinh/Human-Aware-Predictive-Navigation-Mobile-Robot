#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 Node: Direct RGB-D → BEV v2 (tf2 + LiDAR KD-tree + incremental grid)
"""
import numpy as np, math, time, rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CameraInfo, LaserScan
from vision_msgs.msg import Detection2DArray
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import message_filters
import tf2_ros
import tf2_py
from scipy import stats  # Cho trim_mean function


#from object_detection_pkg.msg import PersonTrajectory
#from object_detection_pkg.msg import PersonTrajectoryArray
from std_msgs.msg import String, Header  # Use String instead
import json


# Cách 1: Import rõ ràng tại đầu file
import tf2_geometry_msgs
from geometry_msgs.msg import Point

#tf_transformations
from scipy.spatial import cKDTree           # KD-tree
from sklearn.cluster import DBSCAN          # clustering
from rcl_interfaces.msg import SetParametersResult

from scipy.signal import find_peaks
from sklearn.mixture import GaussianMixture

import tf2_geometry_msgs.tf2_geometry_msgs
from geometry_msgs.msg import TransformStamped
import copy
import cv2
from dataclasses import dataclass, field



# ────────────────────────────────────────────────────────────────────────────
@dataclass
class TrackState:
    """Đối tượng lưu trữ thông tin người đang theo dõi"""
    pos: Tuple[float, float]
    radius: float
    confidence_level: str
    last_update: float
    
    # Motion prediction (giữ nguyên)
    position_history: List[Tuple[float, float, float]]
    velocity: Tuple[float, float]
    acceleration: Tuple[float, float]
    motion_model: str
    prediction_confidence: float
    
    # === THÊM MỚI CHO OCCLUSION ===
    last_depth: float = None          # Depth gần nhất
    occluded_since: float = None      # Thời điểm bắt đầu bị che khuất
    is_occluded: bool = False         # Flag đang bị che khuất
    depth_history: List[float] = None # Lịch sử depth values
    
    # Vòng đời track: "ACTIVE" | "OCCLUDED" | "LOST"
    # ACTIVE   = được detect trực tiếp trong frame hiện tại
    # OCCLUDED = là sub-track do GMM phân tích (bị che khuất bởi người khác)
    # LOST     = tracker vừa mất dấu, đang trong grace period ngắn
    track_state: str = "ACTIVE"
    
    def __post_init__(self):
        if not hasattr(self, 'position_history'):
            self.position_history = []
        if self.depth_history is None:
            self.depth_history = []


class KalmanTracker:
    """
    Kalman Filter for smooth human tracking and prediction
    State: [x, y, vx, vy]
    Measurement: [x, y]
    """
    def __init__(self, initial_pos: Tuple[float, float]):
        # Initialize 4-state, 2-measurement Kalman filter
        self.kf = cv2.KalmanFilter(4, 2, 0)
        
        # State transition matrix (constant velocity model)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Process noise (uncertainty in motion model)
        self.kf.processNoiseCov = np.array([
            [0.01, 0,    0,    0],
            [0,    0.01, 0,    0],
            [0,    0,    0.1,  0],
            [0,    0,    0,    0.1]
        ], dtype=np.float32)
        
        # Measurement noise (sensor uncertainty) — higher = smoother but slower to follow
        # 0.5 is a good balance for walking humans: reduces depth noise while staying responsive
        self.kf.measurementNoiseCov = np.array([
            [0.5, 0],
            [0,   0.5]
        ], dtype=np.float32)
        
        # Initial state - MUST be column vector (4x1)
        self.kf.statePre = np.array([
            [initial_pos[0]], 
            [initial_pos[1]], 
            [0.0], 
            [0.0]
        ], dtype=np.float32)
        
        self.kf.statePost = self.kf.statePre.copy()
        
        # Error covariance
        self.kf.errorCovPre = np.eye(4, dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        
        self.last_update_time = None
        
    def update(self, measurement: Tuple[float, float], timestamp: float,
               high_uncertainty: bool = False):
        """Update Kalman filter with new measurement.
        
        Args:
            high_uncertainty: Nếu True (track đang bị occlusion), inflate measurement
                              noise để Kalman bớt tin vào measurement ᬍc tính toán,
                              dựa nhiều hơn vào prediction. Giữ velocity ổn định.
        """
        # Update dt in transition matrix
        if self.last_update_time is not None:
            dt = timestamp - self.last_update_time
            dt = np.clip(dt, 0.001, 1.0)  # Limit dt to reasonable values
            self.kf.transitionMatrix[0, 2] = dt
            self.kf.transitionMatrix[1, 3] = dt
        
        # Tăng measurement noise khi occlusion → Kalman chủ yếu dựa vào prediction
        base_noise = 0.1
        noise_scale = 20.0 if high_uncertainty else 1.0
        self.kf.measurementNoiseCov = np.array([
            [base_noise * noise_scale, 0],
            [0, base_noise * noise_scale]
        ], dtype=np.float32)
        
        # Predict
        prediction = self.kf.predict()
        
        # Update with measurement - MUST be column vector
        meas = np.array([[measurement[0]], [measurement[1]]], dtype=np.float32)
        self.kf.correct(meas)
        
        self.last_update_time = timestamp
        
    def predict_future(self, horizon: float, interval: float) -> List[Tuple[float, float, float]]:
        """
        Predict future positions with uncertainty
        Returns: [(x, y, confidence), ...]
        """
        predictions = []
        
        # Save current state
        saved_state = self.kf.statePost.copy()
        saved_cov = self.kf.errorCovPost.copy()
        saved_transition = self.kf.transitionMatrix.copy()
        
        num_steps = int(horizon / interval)
        for i in range(1, num_steps + 1):
            # Set dt for this prediction step
            self.kf.transitionMatrix[0, 2] = interval
            self.kf.transitionMatrix[1, 3] = interval
            
            # Predict
            prediction = self.kf.predict()
            
            # Extract position - handle both 1D and 2D arrays
            if prediction.ndim == 1:
                x, y = float(prediction[0]), float(prediction[1])
            else:
                x, y = float(prediction[0, 0]), float(prediction[1, 0])
            
            # Calculate confidence from covariance
            position_cov = self.kf.errorCovPre[:2, :2]
            uncertainty = np.sqrt(np.trace(position_cov))
            confidence = 1.0 / (1.0 + uncertainty * 0.5)
            
            # Decay confidence over time
            time_decay = 1.0 - (i * interval / horizon) * 0.5
            final_confidence = np.clip(confidence * time_decay, 0.1, 1.0)
            
            predictions.append((x, y, final_confidence))
        
        # Restore state
        self.kf.statePost = saved_state
        self.kf.errorCovPost = saved_cov
        self.kf.transitionMatrix = saved_transition
        
        return predictions
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate"""
        state = self.kf.statePost
        if state.ndim == 1:
            return (float(state[2]), float(state[3]))
        else:
            return (float(state[2, 0]), float(state[3, 0]))
    
    def get_position(self) -> Tuple[float, float]:
        """Get current position estimate"""
        state = self.kf.statePost
        if state.ndim == 1:
            return (float(state[0]), float(state[1]))
        else:
            return (float(state[0, 0]), float(state[1, 0]))
        


# ────────────────────────────────────────────────────────────────────────────
class BEVTransform(Node):
    """Nút chính"""
    def __init__(self):
        super().__init__("bev_transform_v2")

        # ═════════════ Tham số runtime ═════════════
        self.declare_parameters(
            namespace='',
            parameters=[
                ('bev_size',            20.0),
                ('bev_resolution',      0.1),
                ('timeout_sec',         1.0),
                ('lidar_angle_tol',     0.60),
                ('lidar_dist_tol',      0.3),  #0.6
                ('depth_band_tol',      0.30),
            ]
        )

        # Tải tham số
        self.bev_size        = self.get_parameter('bev_size').value
        self.bev_resolution  = self.get_parameter('bev_resolution').value
        self.timeout_sec     = self.get_parameter('timeout_sec').value
        self.lidar_angle_tol = self.get_parameter('lidar_angle_tol').value
        self.lidar_dist_tol  = self.get_parameter('lidar_dist_tol').value
        self.depth_band_tolerance = self.get_parameter('depth_band_tol').value

        # Lưới occupancy uint8
        self.bev_cells  = int(self.bev_size / self.bev_resolution)
        self.grid = np.zeros((self.bev_cells, self.bev_cells), dtype=np.uint8)
        self.robot_center = (self.bev_cells // 2, self.bev_cells // 2)

        # Khác
        self.bridge = CvBridge()
        self.K = None; self.fx = self.fy = self.cx = self.cy = None
        self.active_tracks: Dict[int, TrackState] = {}
        self.kd_tree: Optional[cKDTree] = None
        self.lidar_xy: Optional[np.ndarray] = None
        self.latest_lidar_stamp = None
        self.deleted_ids = set()
        # tf2
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=3))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ROS I/O
        self.setup_subscriptions()
        self.setup_publishers()

        # Timer để prune tracks kể cả khi không có detection
        self.create_timer(0.5, self._prune_timer_cb)

        # Dynamic reconfigure qua set_parameters_callback
        self.add_on_set_parameters_callback(self._on_param_change)

        self.get_logger().info("🚀 BEV v5 ready")

        # Motion prediction parameters
        self.declare_parameters(
            namespace='motion',
            parameters=[
                ('prediction_horizon', 2.0),     
                ('min_velocity_threshold', 0.1), 
                ('max_history_length', 10),      
                ('prediction_interval', 1.0),    
            ]
        )


        self.declare_parameters(
            namespace='visualization',
            parameters=[
                ('show_trajectories', True),
                ('show_confidence_points', True),
                ('trajectory_length', 10),
            ]
        )

        self.prediction_horizon = self.get_parameter('motion.prediction_horizon').value
        self.min_velocity_threshold = self.get_parameter('motion.min_velocity_threshold').value
        self.max_history_length = self.get_parameter('motion.max_history_length').value
        self.prediction_interval = self.get_parameter('motion.prediction_interval').value
        
        self.show_trajectories = self.get_parameter('visualization.show_trajectories').value
        self.show_confidence_points = self.get_parameter('visualization.show_confidence_points').value
        self.trajectory_length = self.get_parameter('visualization.trajectory_length').value
        

        self.get_logger().info(f"🚀 Motion prediction parameters: {self.prediction_horizon}, {self.prediction_interval} ")


        # Publisher cho trajectory prediction
        self.trajectory_pub = self.create_publisher(
            String, '/person_trajectories', 10
        )
        self.variance_weight = 1.0

         # Add tracking for previous states
        self.previous_tracks = {}  # Store previous frame's tracks
        self.dirty_cells = set()   # Track which cells need updating

        self.kalman_trackers = {}
    

        # Thêm parameters cho occlusion detection
        self.declare_parameters(
            namespace='occlusion',
            parameters=[
                ('enabled', True),
                ('min_depth_difference', 0.45),  # Giảm từ 0.5 xuống 0.45
                ('min_points_per_person', 40),   # Giảm từ 50 xuống 40
                # Bỏ histogram_bins vì không dùng nữa
                ('temporal_frames', 3),          # Thêm mới: số frame để confirm
                ('disappear_timeout', 0.5),      # Thêm mới: thời gian chờ trước khi xóa
            ]
        )
        
        # Load parameters
        self.occlusion_enabled = self.get_parameter('occlusion.enabled').value
        self.min_depth_diff = self.get_parameter('occlusion.min_depth_difference').value
        self.min_points = self.get_parameter('occlusion.min_points_per_person').value
        self.temporal_frames = self.get_parameter('occlusion.temporal_frames').value
        self.disappear_timeout = self.get_parameter('occlusion.disappear_timeout').value
        
        # Thêm tracking cho temporal confirmation
        self.depth_history = {}  # Lưu lịch sử depth cho mỗi track
        self.occlusion_counter = {}  # Đếm số frame liên tiếp phát hiện occlusion

    def _update_motion_state(self, track_id: int, current_pos: Tuple[float, float], 
                            timestamp: float, depth: float = None) -> TrackState:
        """Enhanced motion state update với Kalman filtering và occlusion handling"""
        
        # Initialize or update Kalman filter
        if track_id not in self.kalman_trackers:
            self.kalman_trackers[track_id] = KalmanTracker(current_pos)
            # For new tracker, just return basic state
            return TrackState(
                pos=current_pos,
                radius=0.3,
                confidence_level="CAMERA_ONLY",
                last_update=timestamp,
                position_history=[(current_pos[0], current_pos[1], timestamp)],
                velocity=(0.0, 0.0),
                acceleration=(0.0, 0.0),
                motion_model="STOPPED",
                prediction_confidence=0.5,
                last_depth=depth,  # Thêm depth vào initial state
                occluded_since=None,
                is_occluded=False,
                depth_history=[depth] if depth else []
            )
        
        # Update Kalman filter
        # is_occluded_track: nếu track này là sub-track GMM (vị trí ước tính, kém chính xác)
        is_occluded_track = isinstance(track_id, str) and '_' in str(track_id)
        MAX_WALKING_SPEED = 2.0  # m/s — người đi bộ tối đa
        MAX_POS_JUMP = 0.4       # m/frame — giới hạn bước nhảy vị trí
        
        try:
            self.kalman_trackers[track_id].update(
                current_pos, timestamp, high_uncertainty=is_occluded_track
            )
            filtered_pos = self.kalman_trackers[track_id].get_position()
            raw_velocity = self.kalman_trackers[track_id].get_velocity()
            
            # Giới hạn bước nhảy vị trí: nếu Kalman đưa ra vị trí quá xa so với vị trí hiện tại
            # (do measurement bị nhiễu hoặc ID switch), chỉ di chuyển tối đa MAX_POS_JUMP mỗi frame
            if track_id in self.active_tracks:
                old_pos = self.active_tracks[track_id].pos
                dist = math.sqrt((filtered_pos[0]-old_pos[0])**2 + (filtered_pos[1]-old_pos[1])**2)
                if dist > MAX_POS_JUMP:
                    ratio = MAX_POS_JUMP / dist
                    filtered_pos = (
                        old_pos[0] + (filtered_pos[0] - old_pos[0]) * ratio,
                        old_pos[1] + (filtered_pos[1] - old_pos[1]) * ratio
                    )
            
            # Clamp velocity để tránh jump khi position estimate sai
            speed = math.sqrt(raw_velocity[0]**2 + raw_velocity[1]**2)
            if speed > MAX_WALKING_SPEED:
                scale = MAX_WALKING_SPEED / speed
                filtered_velocity = (raw_velocity[0] * scale, raw_velocity[1] * scale)
            else:
                filtered_velocity = raw_velocity
        except Exception as e:
            self.get_logger().warn(f"Kalman update failed for track {track_id}: {e}")
            filtered_pos = current_pos
            filtered_velocity = (0.0, 0.0)
        
        if track_id in self.active_tracks:
            track = self.active_tracks[track_id]
            
            # Update với Kalman filtered values
            track.pos = filtered_pos
            track.velocity = filtered_velocity
            
            # === OCCLUSION HANDLING (chỉ khi có depth) ===
            if depth is not None:
                if not hasattr(track, 'depth_history'):
                    track.depth_history = []
                track.depth_history.append(depth)
                if len(track.depth_history) > 5:
                    track.depth_history.pop(0)
                track.last_depth = depth
            
            # Update position history
            track.position_history.append((filtered_pos[0], filtered_pos[1], timestamp))
            if len(track.position_history) > self.max_history_length:
                track.position_history.pop(0)
            
            # Calculate acceleration
            if len(track.position_history) >= 2:
                track.acceleration = self._calculate_acceleration(track.position_history)
            else:
                track.acceleration = (0.0, 0.0)
            
            # Classify motion
            speed = math.sqrt(filtered_velocity[0]**2 + filtered_velocity[1]**2)
            accel_mag = math.sqrt(track.acceleration[0]**2 + track.acceleration[1]**2)
            
            if speed < self.min_velocity_threshold:
                track.motion_model = "STOPPED"
            elif accel_mag < 0.5:
                track.motion_model = "LINEAR"
            else:
                track.motion_model = "CURVED"
            
            track.last_update = timestamp
            track.prediction_confidence = 0.8
            
        else:
            # Create new track
            track = TrackState(
                pos=filtered_pos,
                radius=0.3,
                confidence_level="CAMERA_ONLY",
                last_update=timestamp,
                position_history=[(filtered_pos[0], filtered_pos[1], timestamp)],
                velocity=filtered_velocity,
                acceleration=(0.0, 0.0),
                motion_model="STOPPED",
                prediction_confidence=0.6,
                last_depth=depth,
                occluded_since=None,
                is_occluded=False,
                depth_history=[depth] if depth else []
            )
        
        return track



    def _calculate_velocity(self, history: List[Tuple[float, float, float]]) -> Tuple[float, float]:
        """Tính vận tốc trung bình từ lịch sử vị trí"""
        if len(history) < 2:
            return (0.0, 0.0)
            
        # Sử dụng weighted average của 3 frame gần nhất
        recent_history = history[-3:]
        total_vx = total_vy = total_weight = 0.0
        
        for i in range(1, len(recent_history)):
            x1, y1, t1 = recent_history[i-1]
            x2, y2, t2 = recent_history[i]
            
            dt = t2 - t1
            if dt > 0:
                vx = (x2 - x1) / dt
                vy = (y2 - y1) / dt
                
                # Trọng số cao hơn cho measurement gần nhất
                weight = i / len(recent_history)
                total_vx += vx * weight
                total_vy += vy * weight
                total_weight += weight
                
        if total_weight > 0:
            return (total_vx / total_weight, total_vy / total_weight)
        return (0.0, 0.0)

    def _calculate_acceleration(self, history: List[Tuple[float, float, float]]) -> Tuple[float, float]:
        """Tính gia tốc từ thay đổi vận tốc"""
        if len(history) < 3:
            return (0.0, 0.0)
            
        # Tính vận tốc tại 2 thời điểm gần nhất
        x1, y1, t1 = history[-3]
        x2, y2, t2 = history[-2] 
        x3, y3, t3 = history[-1]
        
        dt1 = t2 - t1
        dt2 = t3 - t2
        
        if dt1 > 0 and dt2 > 0:
            vx1 = (x2 - x1) / dt1
            vy1 = (y2 - y1) / dt1
            vx2 = (x3 - x2) / dt2
            vy2 = (y3 - y2) / dt2
            
            ax = (vx2 - vx1) / ((dt1 + dt2) / 2)
            ay = (vy2 - vy1) / ((dt1 + dt2) / 2)
            

            # Physical constraints cho người đi bộ
            MAX_HUMAN_ACCEL = 3.0  # m/s² - realistic for walking
            accel_magnitude = math.sqrt(ax**2 + ay**2)
            
            if accel_magnitude > MAX_HUMAN_ACCEL:
                # Scale down nhưng giữ hướng
                scale = MAX_HUMAN_ACCEL / accel_magnitude
                ax *= scale
                ay *= scale 

            return (ax, ay)
        return (0.0, 0.0)

    def _classify_motion(self, velocity: Tuple[float, float], 
                        acceleration: Tuple[float, float]) -> str:
        """Phân loại pattern chuyển động"""
        speed = math.sqrt(velocity[0]**2 + velocity[1]**2)
        accel_mag = math.sqrt(acceleration[0]**2 + acceleration[1]**2)
        
        if speed < self.min_velocity_threshold:
            return "STOPPED"
        elif accel_mag < 3:  # gia tốc thấp
            return "LINEAR"
        else:
            return "CURVED"

    def _calculate_prediction_confidence(self, track: TrackState) -> float:
        """Tính độ tin cậy prediction dựa trên consistency"""
        if len(track.position_history) < 3:
            return 0.3
            
        # Đánh giá consistency của velocity
        recent_velocities = []
        for i in range(2, len(track.position_history)):
            x1, y1, t1 = track.position_history[i-1]
            x2, y2, t2 = track.position_history[i]
            dt = t2 - t1
            if dt > 0:
                vx = (x2 - x1) / dt
                vy = (y2 - y1) / dt
                recent_velocities.append((vx, vy))
        
        if len(recent_velocities) < 2:
            return 0.3
            
        # Tính variance của velocity
        vx_vals = [v[0] for v in recent_velocities]
        vy_vals = [v[1] for v in recent_velocities]
        
        vx_var = np.var(vx_vals) if len(vx_vals) > 1 else 0
        vy_var = np.var(vy_vals) if len(vy_vals) > 1 else 0
        
        total_var = vx_var + vy_var
        # Xem xét nhiều factors
        factors = []
        
        # 1. Variance factor
        variance_factor = 1.0 / (1.0 + total_var * self.variance_weight)
        factors.append(variance_factor)
        
        # 2. History length factor
        history_factor = min(1.0, len(track.position_history) / 5.0)
        factors.append(history_factor)
        
        # 3. LiDAR validation factor
        lidar_factor = 1.0 if track.confidence_level == "LIDAR_VALIDATED" else 0.7
        factors.append(lidar_factor)
        
        # Weighted average
        confidence = np.average(factors, weights=[0.4, 0.3, 0.3])
        return np.clip(confidence, 0.1, 0.95)

    def _predict_trajectory(self, track: TrackState) -> List[Tuple[float, float, float]]:
        """Enhanced trajectory prediction using Kalman filter"""
        
        # Check if we have Kalman tracker for this track
        # Need to handle both int and string track IDs
        track_id = None
        for tid, t in self.active_tracks.items():
            if t == track:
                track_id = tid
                break
        
        # Use Kalman filter for prediction if available
        if track_id and track_id in self.kalman_trackers:
            try:
                predictions = self.kalman_trackers[track_id].predict_future(
                    self.prediction_horizon, 
                    self.prediction_interval
                )
                return predictions
            except Exception as e:
                self.get_logger().warn(f"Kalman prediction failed: {e}")
        
        # Fallback to physics-based prediction
        predictions = []
        
        if track.motion_model == "STOPPED":
            # Stationary - predict at current position
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = (i + 1) * self.prediction_interval
                confidence = track.prediction_confidence * (1.0 - t/self.prediction_horizon)
                predictions.append((track.pos[0], track.pos[1], max(0.1, confidence)))
                
        elif track.motion_model == "LINEAR":
            # Constant velocity model
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = (i + 1) * self.prediction_interval
                pred_x = track.pos[0] + track.velocity[0] * t
                pred_y = track.pos[1] + track.velocity[1] * t
                confidence = track.prediction_confidence * (1.0 - 0.3*t/self.prediction_horizon)
                predictions.append((pred_x, pred_y, max(0.1, confidence)))
                
        elif track.motion_model == "CURVED":
            # Constant acceleration model
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = (i + 1) * self.prediction_interval
                pred_x = (track.pos[0] + 
                        track.velocity[0] * t + 
                        0.5 * track.acceleration[0] * t**2)
                pred_y = (track.pos[1] + 
                        track.velocity[1] * t + 
                        0.5 * track.acceleration[1] * t**2)
                confidence = track.prediction_confidence * (1.0 - 0.5*t/self.prediction_horizon)
                predictions.append((pred_x, pred_y, max(0.1, confidence)))
        
        return predictions

    
    def _prune_timer_cb(self):
        """Timer callback: prune stale tracks định kỳ kể cả khi không có detection"""
        now = time.monotonic()  # Dùng wall-clock, độc lập với ROS sim time
        if self._prune_tracks(now):
            # Nếu có track bị xóa, publish grid và markers trống ngay lập tức
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            header.frame_id = "base_link"
            self._update_grid_simple()
            self._publish_grid(header)
            self._publish_markers(header)
            self._publish_trajectories(header)

    def _prune_tracks(self, now):
        """Pruning theo 3 trạng thái. now phải là time.monotonic()."""
        to_del = []
        
        for tid, st in self.active_tracks.items():
            time_since_update = now - st.last_update
            
            if st.track_state == "OCCLUDED":
                # OCCLUDED: cho thêm disappear_timeout để dự đoán vị trí
                timeout = self.timeout_sec + self.disappear_timeout
            else:
                # ACTIVE và LOST đều dùng timeout_sec bình thường
                timeout = self.timeout_sec
            
            self.get_logger().debug(
                f"Track {tid} [{st.track_state}]: diff={time_since_update:.2f}s / {timeout:.2f}s"
            )
            
            if time_since_update > timeout:
                to_del.append(tid)
        
        for tid in to_del:
            self.get_logger().info(f"Removing track {tid} (timeout)")
            del self.active_tracks[tid]
            if tid in self.kalman_trackers:
                del self.kalman_trackers[tid]
            if tid in self.depth_history:
                del self.depth_history[tid]
            if tid in self.previous_tracks:
                del self.previous_tracks[tid]
        
        return len(to_del) > 0


    # ────────────────── 1. ROS Interfaces ──────────────────
    def setup_subscriptions(self):
        self.create_subscription(CameraInfo, '/camera/depth/camera_info',
                                 self.camera_info_cb, 10)

        # LiDAR
        lidar_qos = rclpy.qos.QoSProfile(
            depth=20,
            reliability=rclpy.qos.QoSReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LaserScan, '/scan_lidar',
                                 self.lidar_cb, lidar_qos)
        # Define a QoS profile for the detection topic
        detection_qos = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.QoSReliabilityPolicy.RELIABLE)

        # Depth & detection sync
        depth_sub = message_filters.Subscriber(
            self, Image, '/camera/depth/image_raw', qos_profile=lidar_qos)
        det_sub   = message_filters.Subscriber(
            self, Detection2DArray, '/object_tracking/detections', qos_profile=detection_qos)
        sync = message_filters.ApproximateTimeSynchronizer(
            [depth_sub, det_sub], 30, 0.3)
        sync.registerCallback(self.synced_cb)

    def setup_publishers(self):
        self.grid_pub   = self.create_publisher(OccupancyGrid,
                                                '/bev_occupancy_grid', 10)
        self.marker_pub = self.create_publisher(MarkerArray,
                                                '/bev_person_circles', 10)

    # ────────────────── 2. Callback functions ──────────────────
    def camera_info_cb(self, msg: CameraInfo):
        if self.K is not None:
            return
        self.K  = np.array(msg.k, dtype=float).reshape(3, 3)
        self.fx, self.fy = self.K[0, 0], self.K[1, 1]
        self.cx, self.cy = self.K[0, 2], self.K[1, 2]
        self.cam_frame   = msg.header.frame_id
        self.get_logger().info(f"📷 Camera matrix loaded ({self.cam_frame})")

    def lidar_cb(self, scan: LaserScan):
        """Optimized LiDAR callback với batch transform"""
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        ranges = np.array(scan.ranges)
        mask = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        ranges, angles = ranges[mask], angles[mask]
        
        if len(ranges) == 0:
            return
        
        # Tạo điểm trong khung scan
        xs = ranges * np.cos(angles)
        ys = ranges * np.sin(angles)
        
        try:
            # Lấy transform một lần
            transform = self.tf_buffer.lookup_transform(
                "base_link",
                scan.header.frame_id,
                scan.header.stamp,
                Duration(seconds=0.1)
            )
            
            # Batch transform using matrix multiplication
            points_base_link = self._batch_transform_points(
                xs, ys, transform
            )
            
            if len(points_base_link) > 0:
                self.lidar_xy = points_base_link
                self.kd_tree = cKDTree(self.lidar_xy)
                
        except Exception as e:
            self.get_logger().warn(f"Transform failed: {str(e)}")
        
        self.latest_lidar_stamp = scan.header.stamp

    def _batch_transform_points(self, xs, ys, transform: TransformStamped):
        """
        Batch transform all points at once using matrix multiplication
        10-100x faster than individual transforms!
        """
        # Extract rotation quaternion
        q = transform.transform.rotation
        
        # Convert quaternion to rotation matrix
        # Using formula from tf_transformations
        x, y, z, w = q.x, q.y, q.z, q.w
        
        # Rotation matrix from quaternion
        rot_matrix = np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
        ])
        
        # Translation vector
        t = transform.transform.translation
        translation = np.array([t.x, t.y, t.z])
        
        # Create homogeneous coordinates for all points
        num_points = len(xs)
        points_3d = np.vstack([xs, ys, np.zeros(num_points)])
        
        # Apply rotation and translation in one go
        transformed_points = rot_matrix @ points_3d + translation.reshape(3, 1)
        
        # Return only x,y coordinates
        return transformed_points[:2, :].T

    def _analyze_depth_distribution(self, roi):
        """
        Enhanced depth analysis using Gaussian Mixture Model
        với median filtering và temporal confirmation
        """
        # Nếu occlusion detection bị tắt
        if not self.occlusion_enabled:
            clean = self._filter_depth(roi)
            if clean is None:
                return None
            return [float(np.median(clean))]
        
        # ===== BƯỚC 1: Làm mịn ROI với median filter =====
        # Chuyển ROI về uint16 để dùng cv2.medianBlur

        
        #roi_uint16 = (roi * 1000).astype(np.uint16)  # Convert m to mm
        roi_filtered = cv2.medianBlur(roi, 3)
        #roi_filtered = roi_filtered.astype(np.float32) / 1000  # Convert back to m
        
        # ===== BƯỚC 2: Tiền xử lý và lọc outliers =====
        mask = np.isfinite(roi_filtered) & (roi_filtered > 0.15) & (roi_filtered < 10.0)
        depths = roi_filtered[mask].reshape(-1, 1)
        
        if depths.shape[0] < self.min_points:
            return None
        
        
        # Lọc outliers bằng IQR (Interquartile Range)
        q1, q3 = np.percentile(depths, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        depths = depths[(depths >= lower_bound) & (depths <= upper_bound)]
        
        if depths.shape[0] < self.min_points:
            return None
        
        # ===== BƯỚC 3: Gaussian Mixture Model =====
        try:
            best_k = 1
            best_bic = np.inf
            best_gmm = None
            
            # Thử từ 1 đến 3 Gaussians
            for k in range(1, min(4, len(depths) // 20 + 1)):  # Đảm bảo đủ data cho mỗi component
                try:
                    gmm = GaussianMixture(
                        n_components=k, 
                        covariance_type='full',
                        max_iter=100,
                        n_init=3,
                        random_state=42
                    )
                    gmm.fit(depths)
                    bic = gmm.bic(depths)
                    
                    # Penalty cho nhiều components để tránh overfitting
                    bic_penalty = bic + k * 100  
                    
                    if bic_penalty < best_bic:
                        best_bic = bic_penalty
                        best_k = k
                        best_gmm = gmm
                except:
                    continue
            
            if best_gmm is None:
                # Fallback to median if GMM fails
                return [float(np.median(depths))]
            
            # ===== BƯỚC 4: Lấy và validate các depth centers =====
            means = np.sort(best_gmm.means_.flatten())
            
            # Lấy variance của mỗi component để đánh giá độ tin cậy
            variances = np.sqrt(best_gmm.covariances_.flatten())
            
            # Chỉ giữ components có variance nhỏ (tập trung)
            valid_means = []
            for i, (mean, var) in enumerate(zip(means, variances[:len(means)])):
                if var < 0.3:  # Threshold cho variance
                    valid_means.append(mean)
            
            if len(valid_means) == 0:
                valid_means = [means[0]]  # Ít nhất giữ 1 depth
            
            # ===== BƯỚC 5: Merge các depths quá gần nhau =====
            final_depths = [valid_means[0]]
            for depth in valid_means[1:]:
                if depth - final_depths[-1] >= self.min_depth_diff:
                    final_depths.append(depth)
                else:
                    # Merge: lấy trung bình có trọng số
                    final_depths[-1] = (final_depths[-1] + depth) / 2
            
            # Log khi phát hiện multiple people
            if len(final_depths) > 1:
                self.get_logger().info(
                    f"🔍 GMM detected {len(final_depths)} people at depths: "
                    f"{[f'{d:.2f}m' for d in final_depths]}"
                )
            
            return final_depths[:3]  # Giới hạn tối đa 3 người
            
        except Exception as e:
            self.get_logger().warn(f"GMM analysis failed: {e}, using fallback")
            # Fallback to simple median
            return [float(np.median(depths))]

    # def _analyze_depth_distribution(self, roi):
    #     """
    #     Simplified depth analysis - disable GMM và occlusion detection
    #     Chỉ lọc depth và trả về giá trị trung bình đơn giản
    #     """
        
    #     # ===== BƯỚC 1: Tiền xử lý cơ bản =====
    #     # Lọc các giá trị hợp lệ
    #     mask = np.isfinite(roi) & (roi > 0.15) & (roi < 20.0)
    #     depths = roi[mask]
        
    #     if depths.size < 30:  # Cần ít nhất 30 điểm
    #         return None
        
    #     # ===== BƯỚC 2: Lọc outliers bằng IQR =====
    #     q1, q3 = np.percentile(depths, [25, 75])
    #     iqr = q3 - q1
        
    #     # Nếu IQR quá nhỏ (depth rất đồng nhất), mở rộng range một chút
    #     if iqr < 0.1:
    #         iqr = 0.1
        
    #     lower_bound = q1 - 1.5 * iqr
    #     upper_bound = q3 + 1.5 * iqr
        
    #     # Lọc outliers
    #     filtered_depths = depths[(depths >= lower_bound) & (depths <= upper_bound)]
        
    #     if filtered_depths.size < 20:  # Cần ít nhất 20 điểm sau khi lọc
    #         return None
        
    #     # ===== BƯỚC 3: Lọc thêm bằng median-based filtering =====
    #     median_depth = np.median(filtered_depths)
        
    #     # Chỉ giữ các điểm gần median (trong khoảng ±30cm)
    #     tolerance = 0.30  # 30cm tolerance
    #     final_depths = filtered_depths[
    #         np.abs(filtered_depths - median_depth) <= tolerance
    #     ]
        
    #     if final_depths.size < 15:  # Nếu quá ít điểm, dùng lại filtered_depths
    #         final_depths = filtered_depths
        
    #     # ===== BƯỚC 4: Tính depth cuối cùng =====
    #     # Sử dụng trimmed mean để loại bỏ 10% extreme values
    #     trimmed_mean = stats.trim_mean(final_depths, 0.1)  # Bỏ 5% ở mỗi đầu
        
    #     # Validate kết quả
    #     if not np.isfinite(trimmed_mean) or trimmed_mean <= 0:
    #         # Fallback to median nếu trimmed_mean có vấn đề
    #         result_depth = float(median_depth)
    #     else:
    #         result_depth = float(trimmed_mean)
        
    #     # ===== BƯỚC 5: Log thông tin debug (optional) =====
    #     std_dev = np.std(final_depths)
    #     self.get_logger().debug(
    #         f"📏 Depth analysis: {len(depths)} → {len(filtered_depths)} → {len(final_depths)} points | "
    #         f"Result: {result_depth:.2f}m ± {std_dev:.2f}m"
    #     )
        
    #     # Trả về list với 1 depth duy nhất (để tương thích với code cũ)
    #     return [result_depth]

    
    def synced_cb(self, depth_msg: Image, det_msg: Detection2DArray):
        if self.K is None:
            self.get_logger().warn("Waiting for CameraInfo")
            return

        depth = self._depth_to_np(depth_msg)
        if depth is None:
            return

        # Dùng wall-clock cho track management — độc lập với ROS sim time.
        # ROS sim time có thể bị kẹt ở 0.0 khi Gazebo chưa publish clock.
        curr_stamp = time.monotonic()
        current_frame_ids = set()
        
        for det in det_msg.detections:
            if not self._is_person(det):
                continue

            result = self._extract(det)
            if result[0] is None:
                continue

            track_id, (cx_px, cy_px, w_px, h_px), score = result
            
            # Get depth ROI
            roi = self._roi_depth(depth, cx_px, cy_px, w_px, h_px)
            if roi is None:
                continue
            
            # ===== THAY ĐỔI CHÍNH: Dùng _analyze_depth_distribution =====
            # Analyze depth với GMM mới
            depth_values = self._analyze_depth_distribution(roi)
            if depth_values is None:
                continue
            
            # ===== TEMPORAL CONFIRMATION =====
            # Lưu lịch sử depth cho track này
            if track_id not in self.depth_history:
                self.depth_history[track_id] = []
            
            self.depth_history[track_id].append(len(depth_values))
            
            # Giữ chỉ N frames gần nhất
            if len(self.depth_history[track_id]) > self.temporal_frames:
                self.depth_history[track_id].pop(0)
            
            # Kiểm tra consistency
            if len(self.depth_history[track_id]) >= self.temporal_frames:
                # Đếm số lần phát hiện multiple people
                multi_count = sum(1 for d in self.depth_history[track_id] if d > 1)
                
                # Chỉ xử lý occlusion nếu phát hiện consistently
                if multi_count < self.temporal_frames - 1 and len(depth_values) > 1:
                    # Không đủ consistent, treat as single person
                    self.get_logger().info(
                        f"Track {track_id}: Occlusion not confirmed "
                        f"(only {multi_count}/{self.temporal_frames} frames)"
                    )
                    depth_values = [depth_values[0]]  # Chỉ lấy người gần nhất
            
            # ===== XỬ LÝ MULTIPLE DEPTHS (OCCLUSION) =====
            if len(depth_values) > 1:
                # Có occlusion - xử lý từng người
                self.get_logger().info(
                    f"👥 Track {track_id}: Detected {len(depth_values)} people (occlusion)"
                )
                
                # Xóa base track ID vì nó đã bị split thành các sub-tracks
                if track_id in self.active_tracks:
                    del self.active_tracks[track_id]
                
                for person_idx, person_depth in enumerate(depth_values):
                    # Tạo sub-track ID cho mỗi người
                    if len(depth_values) > 1:
                        sub_track_id = f"{track_id}_{person_idx}"
                    else:
                        sub_track_id = track_id
                    
                    # Tính toán vị trí cho depth này
                    phi = math.atan((cx_px - self.cx) / self.fx)
                    
                    # Điều chỉnh góc một chút cho mỗi người để tách biệt
                    # (người gần sẽ hơi lệch trái, người xa hơi lệch phải)
                    if len(depth_values) > 1:
                        angle_offset = (person_idx - len(depth_values)/2 + 0.5) * 0.02
                        phi = phi + angle_offset
                    
                    # Tính radius (người xa sẽ có bbox nhỏ hơn)
                    depth_ratio = person_depth / depth_values[0]  # Ratio với người gần nhất
                    adjusted_width = w_px / depth_ratio  # Adjust width theo depth
                    radius = self._bbox_radius(adjusted_width, person_depth)
                    
                    # Camera to base_link transform
                    base_xy = self._camera_to_base(person_depth, phi, depth_msg.header.stamp)
                    if base_xy is None:
                        continue
                    
                    # LiDAR fusion (giữ nguyên code cũ)
                    fused_xy, level = self._lidar_fusion(base_xy, phi, person_depth)
                    
                    # Update track
                    self.active_tracks[sub_track_id] = self._update_motion_state(
                        sub_track_id, fused_xy, curr_stamp, person_depth
                    )
                    self.active_tracks[sub_track_id].radius = radius
                    self.active_tracks[sub_track_id].confidence_level = level
                    self.active_tracks[sub_track_id].track_state = "OCCLUDED"
                    self.active_tracks[sub_track_id].is_occluded = True
                    current_frame_ids.add(sub_track_id)
                    
                    self.get_logger().info(
                        f"  ├─ Person {person_idx}: depth={person_depth:.2f}m, "
                        f"pos=({fused_xy[0]:.2f}, {fused_xy[1]:.2f}), {level}"
                    )
            
            # ===== XỬ LÝ SINGLE DEPTH (NORMAL) =====
            else:
                # Khi trở về single person, kế thừa Kalman state từ sub-track để tránh jump vận tốc
                inherited_kalman = None
                for idx in range(4):
                    sub_id = f"{track_id}_{idx}"
                    if sub_id in self.active_tracks:
                        if idx == 0 and sub_id in self.kalman_trackers:
                            inherited_kalman = self.kalman_trackers[sub_id]
                        del self.active_tracks[sub_id]
                        if sub_id in self.kalman_trackers:
                            del self.kalman_trackers[sub_id]

                # Cấy Kalman state kế thừa vào track gốc (nếu chưa có)
                if inherited_kalman is not None and track_id not in self.kalman_trackers:
                    self.kalman_trackers[track_id] = inherited_kalman

                dist = depth_values[0]  # Single depth value
                phi = math.atan((cx_px - self.cx) / self.fx)
                radius = self._bbox_radius(w_px, dist)
                
                # Camera to base_link
                base_xy = self._camera_to_base(dist, phi, depth_msg.header.stamp)
                if base_xy is None:
                    continue
                
                # LiDAR fusion (giữ nguyên code cũ)
                fused_xy, level = self._lidar_fusion(base_xy, phi, dist)
                
                # Update track (giữ nguyên code cũ)
                self.active_tracks[track_id] = self._update_motion_state(
                    track_id, fused_xy, curr_stamp, dist
                )
                self.active_tracks[track_id].radius = radius
                self.active_tracks[track_id].confidence_level = level
                self.active_tracks[track_id].track_state = "ACTIVE"
                self.active_tracks[track_id].is_occluded = False
                current_frame_ids.add(track_id)
        
        # Cập nhật trạng thái: track nào không có trong frame này → LOST
        # (không xóa ngay, để _prune_tracks xử lý với grace period ngắn)
        for tid in set(self.active_tracks.keys()) - current_frame_ids:
            st = self.active_tracks[tid]
            # OCCLUDED tracks giữ nguyên (chúng được quản lý bằng timeout riêng)
            # Chỉ hạ cấp ACTIVE → LOST
            if st.track_state == "ACTIVE":
                st.track_state = "LOST"

        self._prune_tracks(curr_stamp)
        self._update_grid_simple()
        self._publish_grid(depth_msg.header)
        self._publish_markers(depth_msg.header)
        self._publish_trajectories(depth_msg.header)


    def _publish_trajectories(self, header):
        """Publish predicted trajectories as JSON"""
        trajectories_data = {
            'header': {
                'stamp': self.get_clock().now().nanoseconds,
                'frame_id': 'base_link'
            },
            'trajectories': []
        }
        
        for track_id, track in self.active_tracks.items():
            # Convert track_id to int if string
            if isinstance(track_id, str):
                tid = abs(hash(track_id)) % 1000000
            else:
                tid = int(track_id)
            
            # Get predictions
            predictions = self._predict_trajectory(track)
            
            traj_data = {
                'track_id': tid,
                'current_position': {
                    'x': track.pos[0],
                    'y': track.pos[1]
                },
                'velocity': {
                    'x': track.velocity[0],
                    'y': track.velocity[1]
                },
                'motion_model': track.motion_model,
                'prediction_horizon': self.prediction_horizon,
                'predictions': []
            }
            
            for pred_x, pred_y, confidence in predictions:
                traj_data['predictions'].append({
                    'x': pred_x,
                    'y': pred_y,
                    'confidence': confidence
                })
            
            trajectories_data['trajectories'].append(traj_data)
        
        # Publish as JSON string
        msg = String()
        msg.data = json.dumps(trajectories_data)
        self.trajectory_pub.publish(msg)

    # ────────────────── 3. Core helpers ──────────────────
    def _depth_to_np(self, msg: Image):
        try:
            if msg.encoding == '16UC1':
                img = self.bridge.imgmsg_to_cv2(msg).astype(np.float32)*0.001
            elif msg.encoding == '32FC1':
                img = self.bridge.imgmsg_to_cv2(msg)
            else:
                self.get_logger().error(f'Unsupported encoding {msg.encoding}')
                return None
            return img
        except Exception as e:
            self.get_logger().error(str(e)); return None

    def _is_person(self, det):
        try:
            return det.results[0].hypothesis.class_id == 'person'
        except Exception:
            return False

    def _extract(self, det):
        # Đảm bảo xử lý được ID dạng string hoặc rỗng
        if det.id:
            try:
                tid = int(det.id)
            except ValueError:
                tid = det.id
        else:
            # Fallback nếu tracker không cung cấp ID
            tid = hash(det)
        
        # Handle different message structure types
        if hasattr(det.bbox.center, "x"):
            cx = det.bbox.center.x
            cy = det.bbox.center.y
        elif hasattr(det.bbox.center, "position"):
            cx = det.bbox.center.position.x
            cy = det.bbox.center.position.y
        else:
            self.get_logger().error("Unsupported bbox center format")
            return None, None, None
            
        w = det.bbox.size_x
        h = det.bbox.size_y
        
        try:
            score = det.results[0].hypothesis.score
        except (IndexError, AttributeError):
            score = 1.0
            
        return tid, (cx, cy, w, h), score

    def _roi_depth(self, depth, cx, cy, w, h):
        # scale min_roi theo khoảng cách: người xa nhỏ
        min_roi = max(4, int(0.1*w))
        x0 = max(0, int(cx-w/2)); x1 = min(depth.shape[1], int(cx+w/2))
        y0 = max(0, int(cy-h/2)); y1 = min(depth.shape[0], int(cy+h/2))
        if x1-x0 < min_roi or y1-y0 < min_roi:
            return None
        return depth[y0:y1, x0:x1]

    def _filter_depth(self, roi):
        mask = np.isfinite(roi) & (roi > 0.1)
        vals = roi[mask]
        if vals.size < 30:
            return None
        med = np.median(vals)
        good = vals[np.abs(vals-med) < self.depth_band_tolerance]
        return good if good.size >= 30 else None

    def _bbox_radius(self, w_px, dist):
        radius = dist * (w_px/self.fx)/2
        return float(np.clip(radius, 0.15, 0.40))

    def _camera_to_base(self, dist, phi, timestamp):
        try:
            # Tạo point trong frame camera
            p = PointStamped()
            p.header.frame_id = "rgb_camera_sensor_frame"
            p.header.stamp = timestamp
            p.point.x = dist * math.cos(phi)
            p.point.y = -(dist * math.sin(phi))
            p.point.z = 0.0
            
            # Chuyển sang base_link frame
            p_base = self.tf_buffer.transform(p, "base_link", timeout=Duration(seconds=0.1))
            return (p_base.point.x, p_base.point.y)
        except Exception as e:
            self.get_logger().warn(f"tf fail {str(e)}")
            
            #Fallback 
            x_fallback = dist * math.cos(phi)
            y_fallback = -(dist * math.sin(phi))
            return (x_fallback, y_fallback)

    # Adaptive DBSCAN parameters based on point density
    def _adaptive_dbscan(self, pts):
        density = len(pts) / (np.pi * self.lidar_dist_tol**2)
        eps = 0.3 if density > 10 else 0.5
        min_samples = max(2, int(density * 0.3))
        return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts)

    
    # ── LiDAR fusion ──
    def _lidar_fusion(self, base_xy, phi, dist):
        if self.kd_tree is None:
            return base_xy, "CAMERA_ONLY"
            
        # Query KD-tree theo bán kính
        idx = self.kd_tree.query_ball_point(base_xy, r=self.lidar_dist_tol)
        if not idx:
            return base_xy, "CAMERA_ONLY"
        pts = self.lidar_xy[idx]

        # Lọc theo góc
        angles = np.arctan2(pts[:,1], pts[:,0])
        pts = pts[np.abs(angles - (-phi)) < self.lidar_angle_tol]

        if len(pts)==0:
            return base_xy, "CAMERA_ONLY"
        if len(pts)==1:
            fused = 0.7*pts[0] + 0.3*np.array(base_xy)
            return tuple(fused), "LIDAR_ENHANCED"
        # DBSCAN cluster
        labels = self._adaptive_dbscan(pts)
        # lấy cluster lớn nhất
        best = max(set(labels)-{-1}, key=lambda l: np.sum(labels==l), default=None)
        if best is None:
            center = pts.mean(axis=0)
        else:
            center = pts[labels==best].mean(axis=0)
        return tuple(center), "LIDAR_VALIDATED"

    
    # ────────────── FIXED: Grid coordinate mapping ──────────────
    def _world_to_grid(self, world_x: float, world_y: float) -> Tuple[int, int]:
        """
        Chuyển đổi tọa độ world (base_link) sang grid coordinates
        
        **ROS Occupancy Grid Convention:**
        - Origin ở góc trái dưới của grid
        - x tăng sang phải, y tăng lên trên  
        - grid[row, col] với row=0 ở phía dưới cùng
        
        Args:
            world_x, world_y: Tọa độ trong base_link frame (mét)
        Returns:
            (grid_col, grid_row): Tọa độ trong grid array
        """
        # Chuyển từ world coordinates sang grid coordinates
        grid_x = world_x / self.bev_resolution + self.robot_center[0]  # col index
        grid_y = world_y / self.bev_resolution + self.robot_center[1]  # row index from bottom
        
        # Chuyển từ "row from bottom" sang "row from top" (array indexing)
        grid_row = self.bev_cells - 1 - int(grid_y)  # flip y-axis
        grid_col = int(grid_x)
        
        return (grid_col, grid_row)

    def _draw_circle(self, pos: Tuple[float, float], radius: float, value: int):
        """
        Vẽ hình tròn lên occupancy grid với coordinate mapping đã sửa
        
        Args:
            pos: (x, y) trong base_link frame
            radius: Bán kính hình tròn (mét)
            value: Giá trị occupancy (0-100)
        """
        center_col, center_row = self._world_to_grid(pos[0], pos[1])
        grid_radius = int(radius / self.bev_resolution)
        
        # Vẽ hình tròn
        for dx in range(-grid_radius, grid_radius + 1):
            dy_max = int(math.sqrt(max(0, grid_radius*grid_radius - dx*dx)))
            for dy in range(-dy_max, dy_max + 1):
                col = center_col + dx
                row = center_row + dy
                
                # Kiểm tra bounds
                if 0 <= col < self.bev_cells and 0 <= row < self.bev_cells:
                    self.grid[row, col] = value

    def _draw_prediction_area(self, pos: Tuple[float, float], radius: float, confidence: float):
        """
        Vẽ vùng prediction với giá trị proportional với confidence
        
        Args:
            pos: (x, y) vị trí dự đoán trong base_link frame  
            radius: Bán kính vùng ảnh hưởng
            confidence: Độ tin cậy (0.0-1.0)
        """
        # Giá trị occupancy cho prediction area = 70 * confidence  
        prediction_value = int(70 * confidence)  # 0.7 * 100 * confidence
        
        center_col, center_row = self._world_to_grid(pos[0], pos[1])
        grid_radius = int(radius / self.bev_resolution)
        
        # Vẽ hình tròn với giá trị prediction  
        for dx in range(-grid_radius, grid_radius + 1):
            dy_max = int(math.sqrt(max(0, grid_radius*grid_radius - dx*dx)))
            for dy in range(-dy_max, dy_max + 1):
                col = center_col + dx
                row = center_row + dy
                
                # Kiểm tra bounds
                if 0 <= col < self.bev_cells and 0 <= row < self.bev_cells:
                    # Chỉ update nếu cell hiện tại có giá trị thấp hơn
                    # Tránh ghi đè vị trí hiện tại của người (value=100)
                    if self.grid[row, col] < prediction_value:
                        self.grid[row, col] = prediction_value

    def _update_grid_simple(self):
        """
        Simpler approach: just clear and redraw everything
        More reliable but slightly less efficient
        """
        # Clear entire grid
        self.grid.fill(0)
        
        # Draw all current tracks
        for tid, track in self.active_tracks.items():
            # Draw person
            self._draw_circle_safe(track.pos, track.radius, 100)
            
            # Draw predictions if moving
            if track.motion_model != "STOPPED":
                predictions = self._predict_trajectory(track)
                for i, (pred_x, pred_y, confidence) in enumerate(predictions):
                    pred_value = int(70 * confidence)
                    self._draw_circle_safe((pred_x, pred_y), track.radius * 0.8, pred_value)

    def _draw_circle_safe(self, pos: Tuple[float, float], radius: float, value: int):
        """
        Safe circle drawing with bounds checking
        """
        if pos is None or radius <= 0:
            return
            
        center_col, center_row = self._world_to_grid(pos[0], pos[1])
        grid_radius = int(radius / self.bev_resolution)
        
        for dx in range(-grid_radius, grid_radius + 1):
            dy_max = int(math.sqrt(max(0, grid_radius**2 - dx**2)))
            for dy in range(-dy_max, dy_max + 1):
                col = center_col + dx
                row = center_row + dy
                
                # Bounds check
                if 0 <= col < self.bev_cells and 0 <= row < self.bev_cells:
                    # Only update if new value is higher or cell is empty
                    if self.grid[row, col] < value:
                        self.grid[row, col] = value

    # ── Publish ──
    def _publish_grid(self, header):
        """
        Publish occupancy grid với coordinate system đã sửa
        """
        msg = OccupancyGrid()
        msg.header = header
        msg.header.frame_id = "base_link"
        msg.info.resolution = self.bev_resolution
        msg.info.width  = self.bev_cells
        msg.info.height = self.bev_cells
        msg.info.origin.position.x = -self.bev_size/2
        msg.info.origin.position.y = -self.bev_size/2
        msg.info.origin.orientation.w = 1.0
        
        # Convert grid to ROS format
        # ROS expects data row by row, from bottom to top
        # Our grid[0] is top row, so we need to flip vertically
        msg.data = np.flipud(self.grid).flatten().astype(np.int8).tolist()
        self.grid_pub.publish(msg)

    def _publish_markers(self, header):
        """
        Publish markers mượt mà: track và gửi DELETE đích danh cho các ID đã biến mất,
        tránh dùng DELETEALL có thể gây chớp hoặc không xóa sạch trên RViz2.
        """
        if not hasattr(self, 'published_ids'):
            self.published_ids = {
                "person": set(),
                "trajectory": set(),
                "confidence": set()
            }

        arr = MarkerArray()
        current_ids = {
            "person": set(),
            "trajectory": set(),
            "confidence": set()
        }

        LIFETIME = rclpy.duration.Duration(seconds=self.timeout_sec + 0.5).to_msg()

        for tid, st in self.active_tracks.items():
            if isinstance(tid, str):
                numeric_id = abs(hash(tid)) % 1000000
            else:
                numeric_id = int(tid)

            # --- Cylinder ---
            m = Marker()
            m.header = header
            m.header.frame_id = "base_link"
            m.ns = "person"
            m.id = numeric_id
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x, m.pose.position.y = st.pos
            m.pose.position.z = 0.85
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = st.radius * 2
            m.scale.z = 1.7

            # Tính toán độ mờ (alpha fade-out) dựa trên thời gian chưa được update
            now_sec = header.stamp.sec + header.stamp.nanosec / 1e9
            time_since_update = max(0.0, now_sec - st.last_update)
            fade_ratio = min(1.0, time_since_update / (self.timeout_sec + 0.1))
            alpha_val = 0.8 - (fade_ratio * 0.6) # Mờ dần từ 0.8 xuống 0.2

            if isinstance(tid, str) and '_' in tid:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 1.0
            elif st.confidence_level == "LIDAR_VALIDATED":
                m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0
            elif st.confidence_level == "LIDAR_ENHANCED":
                m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
            else:
                m.color.r, m.color.g, m.color.b = 1.0, 0.5, 0.0
            m.color.a = float(alpha_val)
            m.lifetime = LIFETIME
            arr.markers.append(m)
            current_ids["person"].add(numeric_id)

            # --- Trajectory (chỉ khi di chuyển) ---
            speed = math.sqrt(st.velocity[0]**2 + st.velocity[1]**2)
            if speed < self.min_velocity_threshold:
                continue

            predictions = self._predict_trajectory(st)
            if not predictions:
                continue

            line = Marker()
            line.header = header
            line.header.frame_id = "base_link"
            line.ns = "trajectory"
            line.id = numeric_id
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.05
            if st.motion_model == "LINEAR":
                line.color.r, line.color.g, line.color.b = 0.0, 0.8, 1.0
            elif st.motion_model == "CURVED":
                line.color.r, line.color.g, line.color.b = 1.0, 0.0, 1.0
            else:
                line.color.r, line.color.g, line.color.b = 0.5, 0.5, 0.5
            line.color.a = 0.8
            line.lifetime = LIFETIME

            start_pt = Point()
            start_pt.x, start_pt.y, start_pt.z = st.pos[0], st.pos[1], 0.1
            line.points.append(start_pt)
            for pred_x, pred_y, _ in predictions:
                p = Point()
                p.x, p.y, p.z = pred_x, pred_y, 0.1
                line.points.append(p)
            arr.markers.append(line)
            current_ids["trajectory"].add(numeric_id)

            # --- Confidence dots ---
            for i, (pred_x, pred_y, confidence) in enumerate(predictions):
                dot_id = numeric_id * 100 + i
                dot = Marker()
                dot.header = header
                dot.header.frame_id = "base_link"
                dot.ns = "confidence"
                dot.id = dot_id
                dot.type = Marker.SPHERE
                dot.action = Marker.ADD
                dot.pose.position.x = pred_x
                dot.pose.position.y = pred_y
                dot.pose.position.z = 0.1
                dot.pose.orientation.w = 1.0
                dot.scale.x = dot.scale.y = dot.scale.z = 0.05 + 0.1 * confidence
                if confidence > 0.7:
                    dot.color.r, dot.color.g, dot.color.b = 0.0, 1.0, 0.0
                elif confidence > 0.4:
                    dot.color.r, dot.color.g, dot.color.b = 1.0, 1.0, 0.0
                else:
                    dot.color.r, dot.color.g, dot.color.b = 1.0, 0.0, 0.0
                dot.color.a = 0.7
                dot.lifetime = LIFETIME
                arr.markers.append(dot)
                current_ids["confidence"].add(dot_id)

        # 3. Gửi lệnh DELETE đích danh cho các ID không còn tồn tại
        for ns in ("person", "trajectory", "confidence"):
            for old_id in self.published_ids[ns]:
                if old_id not in current_ids[ns]:
                    del_m = Marker()
                    del_m.header = header
                    del_m.header.frame_id = "base_link"
                    del_m.ns = ns
                    del_m.id = old_id
                    del_m.action = Marker.DELETE
                    arr.markers.append(del_m)

        # 4. Lưu lại danh sách ID đã publish cho cycle sau
        self.published_ids = current_ids

        self.marker_pub.publish(arr)

    # def _publish_markers(self, header):
    #     """
    #     FIXED: Only publish actual person markers, not predictions
    #     """
    #     arr = MarkerArray()
        
    #     for tid, st in self.active_tracks.items():
    #         # Convert track_id to integer
    #         if isinstance(tid, str):
    #             numeric_id = abs(hash(tid)) % 1000000
    #         else:
    #             numeric_id = int(tid)
            
    #         # MAIN PERSON MARKER ONLY
    #         m = Marker()
    #         m.header = header
    #         m.header.frame_id = "base_link"
    #         m.ns = "person"  # Clear namespace
    #         m.id = numeric_id
    #         m.type = Marker.CYLINDER
    #         m.action = Marker.MODIFY
    #         m.pose.position.x, m.pose.position.y = st.pos
    #         m.pose.position.z = 0.85  # Person height
    #         m.pose.orientation.w = 1.0
    #         m.scale.x = m.scale.y = st.radius * 2
    #         m.scale.z = 1.7
            
    #         # Color by confidence
    #         if st.confidence_level == "LIDAR_VALIDATED":
    #             m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0
    #         elif st.confidence_level == "LIDAR_ENHANCED":
    #             m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
    #         else:
    #             m.color.r, m.color.g, m.color.b = 1.0, 0.5, 0.0
    #         m.color.a = 0.6
    #         m.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
            
    #         arr.markers.append(m)
            
    #         # SKIP PREDICTION VISUALIZATION MARKERS
    #         # (Don't publish trajectory lines and confidence dots)
        
    #     # Handle deleted tracks
    #     for tid in list(self.deleted_ids):
    #         if isinstance(tid, str):
    #             numeric_id = abs(hash(tid)) % 1000000
    #         else:
    #             numeric_id = int(tid)
            
    #         m = Marker()
    #         m.header = header
    #         m.header.frame_id = "base_link"
    #         m.ns = "person"
    #         m.id = numeric_id
    #         m.action = Marker.DELETE
    #         arr.markers.append(m)
            
    #         self.deleted_ids.remove(tid)
        
    #     self.marker_pub.publish(arr)

    
    # ── Dynamic parameter callback ──
    def _on_param_change(self, params):
        for p in params:
            if p.name == 'lidar_angle_tol':
                self.lidar_angle_tol = p.value
            elif p.name == 'lidar_dist_tol':
                self.lidar_dist_tol = p.value
            elif p.name == 'depth_band_tol':
                self.depth_band_tolerance = p.value
        return SetParametersResult(successful=True)

# ────────────────────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = BEVTransform()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
