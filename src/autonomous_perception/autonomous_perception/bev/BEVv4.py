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

from object_detection_pkg.msg import PersonTrajectory
from object_detection_pkg.msg import PersonTrajectoryArray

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



# ────────────────────────────────────────────────────────────────────────────
@dataclass
class TrackState:
    """Đối tượng lưu trữ thông tin người đang theo dõi"""
    pos: Tuple[float, float]      # (x, y) base_link
    radius: float
    confidence_level: str
    last_update: float

    # === MOTION PREDICTION ===
    position_history: List[Tuple[float, float, float]]  # [(x,y,timestamp), ...]
    velocity: Tuple[float, float]      # (vx, vy) m/s
    acceleration: Tuple[float, float]  # (ax, ay) m/s²
    motion_model: str                  # "LINEAR", "CURVED", "STOPPED"
    prediction_confidence: float       # 0.0-1.0
    
    def __post_init__(self):
        # Khởi tạo lịch sử nếu chưa có
        if not hasattr(self, 'position_history'):
            self.position_history = []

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
        
        # Measurement noise (sensor uncertainty)
        self.kf.measurementNoiseCov = np.array([
            [0.1, 0],
            [0,   0.1]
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
        
    def update(self, measurement: Tuple[float, float], timestamp: float):
        """Update Kalman filter with new measurement"""
        # Update dt in transition matrix
        if self.last_update_time is not None:
            dt = timestamp - self.last_update_time
            dt = np.clip(dt, 0.001, 1.0)  # Limit dt to reasonable values
            self.kf.transitionMatrix[0, 2] = dt
            self.kf.transitionMatrix[1, 3] = dt
        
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
                ('lidar_dist_tol',      0.6),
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

        # Timer để prune tracks định kỳ kể cả khi không có detection
        self.create_timer(0.5, self._prune_timer_cb)

        # Dynamic reconfigure qua set_parameters_callback
        self.add_on_set_parameters_callback(self._on_param_change)

        self.get_logger().info("🚀 BEV v3 ready")

        # Motion prediction parameters
        self.declare_parameters(
            namespace='motion',
            parameters=[
                ('prediction_horizon', 1.0),     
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
            PersonTrajectoryArray, '/person_trajectories', 10
        )
        self.variance_weight = 1.0

         # Add tracking for previous states
        self.previous_tracks = {}  # Store previous frame's tracks
        self.dirty_cells = set()   # Track which cells need updating

        self.kalman_trackers = {}
        self.previous_tracks = {}

        # Thêm parameters cho occlusion detection
        self.declare_parameters(
            namespace='occlusion',
            parameters=[
                ('enabled', True),                    # Bật/tắt occlusion detection
                ('min_depth_difference', 0.5),        # Khoảng cách tối thiểu giữa 2 người (meters)
                ('histogram_bins', 20),               # Số bins cho histogram
                ('min_points_per_person', 50),        # Số điểm depth tối thiểu cho 1 người
            ]
        )
        
        # Load parameters
        self.occlusion_enabled = self.get_parameter('occlusion.enabled').value
        self.min_depth_diff = self.get_parameter('occlusion.min_depth_difference').value
        self.histogram_bins = self.get_parameter('occlusion.histogram_bins').value
        self.min_points = self.get_parameter('occlusion.min_points_per_person').value

    def _update_motion_state(self, track_id: int, current_pos: Tuple[float, float], 
                       timestamp: float) -> TrackState:
        """Enhanced motion state update với Kalman filtering"""
        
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
                prediction_confidence=0.5
            )
        
        # Update Kalman filter
        try:
            self.kalman_trackers[track_id].update(current_pos, timestamp)
            
            # Get filtered position and velocity
            filtered_pos = self.kalman_trackers[track_id].get_position()
            filtered_velocity = self.kalman_trackers[track_id].get_velocity()
            
        except Exception as e:
            self.get_logger().warn(f"Kalman update failed for track {track_id}: {e}")
            # Fallback to raw position
            filtered_pos = current_pos
            filtered_velocity = (0.0, 0.0)
        
        if track_id in self.active_tracks:
            track = self.active_tracks[track_id]
            
            # Update with Kalman filtered values
            track.pos = filtered_pos
            track.velocity = filtered_velocity
            
            # Still maintain history for other purposes
            track.position_history.append((filtered_pos[0], filtered_pos[1], timestamp))
            if len(track.position_history) > self.max_history_length:
                track.position_history.pop(0)
            
            # Calculate acceleration from velocity history
            if len(track.position_history) >= 2:
                track.acceleration = self._calculate_acceleration(track.position_history)
            else:
                track.acceleration = (0.0, 0.0)
            
            # Classify motion based on Kalman-filtered velocity
            speed = math.sqrt(filtered_velocity[0]**2 + filtered_velocity[1]**2)
            accel_mag = math.sqrt(track.acceleration[0]**2 + track.acceleration[1]**2)
            
            if speed < self.min_velocity_threshold:
                track.motion_model = "STOPPED"
            elif accel_mag < 0.5:  # Low acceleration
                track.motion_model = "LINEAR"
            else:
                track.motion_model = "CURVED"
            
            track.last_update = timestamp
            
            # Higher confidence with successful Kalman filtering
            track.prediction_confidence = 0.8
            
        else:
            # Create new track with Kalman-filtered values
            track = TrackState(
                pos=filtered_pos,
                radius=0.3,
                confidence_level="CAMERA_ONLY",
                last_update=timestamp,
                position_history=[(filtered_pos[0], filtered_pos[1], timestamp)],
                velocity=filtered_velocity,
                acceleration=(0.0, 0.0),
                motion_model="STOPPED",
                prediction_confidence=0.6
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
        now = self.get_clock().now().nanoseconds / 1e9
        
        old_track_count = len(self.active_tracks)
        self._prune_tracks(now)
        
        # Nếu có track bị xóa (khi object ra khỏi khung hình), ta phải publish cập nhật
        if len(self.active_tracks) != old_track_count:
            from std_msgs.msg import Header
            hdr = Header()
            hdr.stamp = self.get_clock().now().to_msg()
            hdr.frame_id = "base_link"
            
            self._update_grid_simple()
            self._publish_grid(hdr)
            self._publish_markers(hdr)
            self._publish_trajectories(hdr)

    def _prune_tracks(self, now):
        """Enhanced pruning that also cleans up Kalman filters"""
        to_del = []
        for tid, st in self.active_tracks.items():
            if (now - st.last_update) > self.timeout_sec:
                to_del.append(tid)
        
        for tid in to_del:
            del self.active_tracks[tid]
            if tid in self.kalman_trackers:
                del self.kalman_trackers[tid]
            if tid in self.previous_tracks:
                del self.previous_tracks[tid]
            self.deleted_ids.add(tid)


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
        Phân tích depth ROI để detect occlusion
        Returns: 
            - list of depths nếu phát hiện multiple people
            - single depth nếu chỉ có 1 người
            - None nếu không đủ data
        """
        # Nếu occlusion detection bị tắt, dùng method cũ
        if not self.occlusion_enabled:
            clean = self._filter_depth(roi)
            if clean is None:
                return None
            return [float(np.median(clean))]  # Return as list for consistency
        
        # Extract valid depth values
        mask = np.isfinite(roi) & (roi > 0.1)
        vals = roi[mask]
        
        # Không đủ points
        if vals.size < self.min_points:
            return None
        
        # Tạo histogram để check distribution
        hist, bins = np.histogram(vals, bins=self.histogram_bins)
        
        # Tìm peaks trong histogram
        # Peak = có thể là 1 người ở depth đó
        peaks, properties = find_peaks(
            hist, 
            height=np.max(hist) * 0.3,  # Peak phải cao ít nhất 30% của max
            distance=3                    # Peaks phải cách nhau ít nhất 3 bins
        )
        
        # Log để debug
        if len(peaks) > 1:
            self.get_logger().info(f"🔍 Found {len(peaks)} peaks in depth histogram")
        
        # Nếu có nhiều hơn 1 peak → có thể có occlusion
        if len(peaks) >= 2:
            # Lấy depth values tương ứng với peaks
            peak_depths = []
            for peak_idx in peaks:
                # Lấy depth value ở center của bin
                depth_at_peak = (bins[peak_idx] + bins[peak_idx + 1]) / 2
                peak_depths.append(depth_at_peak)
            
            # Sort depths từ gần đến xa
            peak_depths.sort()
            
            # Validate: các depths phải đủ xa nhau
            valid_depths = [peak_depths[0]]  # Always keep first depth
            
            for i in range(1, len(peak_depths)):
                if peak_depths[i] - valid_depths[-1] >= self.min_depth_diff:
                    valid_depths.append(peak_depths[i])
                    
            # Nếu có ít nhất 2 valid depths → occlusion confirmed
            if len(valid_depths) >= 2:
                self.get_logger().info(
                    f"✅ Occlusion confirmed: {len(valid_depths)} people at depths {valid_depths}"
                )
                return valid_depths[:3]  # Limit to max 3 people
        
        # Không có occlusion - return single depth (median)
        median_depth = float(np.median(vals))
        return [median_depth]

    
    
    def synced_cb(self, depth_msg: Image, det_msg: Detection2DArray):
        if self.K is None:
            self.get_logger().warn("Waiting for CameraInfo")
            return

        depth = self._depth_to_np(depth_msg)
        if depth is None:
            return

        curr_stamp = self.get_clock().now().nanoseconds/1e9
        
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
            depth_values = self._analyze_depth_distribution(roi)
            
            if depth_values is None:
                continue
            
            # ===== XỬ LÝ MULTIPLE DEPTHS (OCCLUSION) =====
            if len(depth_values) > 1:
                # Có occlusion - xử lý từng người
                self.get_logger().info(
                    f"👥 Track {track_id}: Detected {len(depth_values)} people (occlusion)"
                )
                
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
                        sub_track_id, fused_xy, curr_stamp
                    )
                    self.active_tracks[sub_track_id].radius = radius
                    self.active_tracks[sub_track_id].confidence_level = level
                    
                    # Log chi tiết
                    self.get_logger().info(
                        f"  ├─ Person {person_idx}: depth={person_depth:.2f}m, "
                        f"pos=({fused_xy[0]:.2f}, {fused_xy[1]:.2f}), {level}"
                    )
            
            # ===== XỬ LÝ SINGLE DEPTH (NORMAL) =====
            else:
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
                    track_id, fused_xy, curr_stamp
                )
                self.active_tracks[track_id].radius = radius
                self.active_tracks[track_id].confidence_level = level
        
        # Phần còn lại giữ nguyên
        self._prune_tracks(curr_stamp)
        self._update_grid_simple()
        self._publish_grid(depth_msg.header)
        self._publish_markers(depth_msg.header)
        self._publish_trajectories(depth_msg.header)


    def _publish_trajectories(self, header):
        """Publish predicted trajectories"""
        msg = PersonTrajectoryArray()
        msg.header = header
        msg.header.frame_id = "base_link"
        
        for track_id, track in self.active_tracks.items():
            traj = PersonTrajectory()
            
            # Convert track_id to int using hash for string IDs
            if isinstance(track_id, str):
                traj.track_id = abs(hash(track_id)) % 1000000
            else:
                traj.track_id = int(track_id)

            traj.current_position.x, traj.current_position.y = track.pos
            traj.velocity.x, traj.velocity.y = track.velocity
            traj.motion_model = track.motion_model
            traj.prediction_time_horizon = self.prediction_horizon
            
            # Dự đoán trajectory
            predictions = self._predict_trajectory(track)
            for pred_x, pred_y, confidence in predictions:
                point = Point()
                point.x, point.y, point.z = pred_x, pred_y, 0.0
                traj.predicted_positions.append(point)
                traj.confidence_levels.append(confidence)
                
            msg.trajectories.append(traj)

            speed = math.sqrt(track.velocity[0]**2 + track.velocity[1]**2)
        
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

    # def _publish_markers(self, header):
    #     """
    #     Fixed version với proper ID handling cho tất cả markers
    #     """
    #     arr = MarkerArray()
        
    #     for tid, st in self.active_tracks.items():
    #         # Convert track ID to integer for all markers
    #         if isinstance(tid, str):
    #             numeric_id = abs(hash(tid)) % 1000000
    #         else:
    #             numeric_id = int(tid)
            
    #         # Main cylinder marker
    #         m = Marker()
    #         m.header = header
    #         m.header.frame_id = "base_link"
    #         m.ns = "person"
    #         m.id = numeric_id
    #         m.type = Marker.CYLINDER
    #         m.action = Marker.MODIFY
    #         m.pose.position.x, m.pose.position.y = st.pos
    #         m.pose.position.z = 0.85
    #         m.pose.orientation.w = 1.0
    #         m.scale.x = m.scale.y = st.radius * 2
    #         m.scale.z = 1.7
            
    #         # Color based on occlusion status
    #         if isinstance(tid, str) and '_' in tid:
    #             # Purple for occluded people
    #             m.color.r, m.color.g, m.color.b = 1.0, 0.0, 1.0
    #         elif st.confidence_level == "LIDAR_VALIDATED":
    #             m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0
    #         elif st.confidence_level == "LIDAR_ENHANCED":
    #             m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
    #         else:
    #             m.color.r, m.color.g, m.color.b = 1.0, 0.5, 0.0
            
    #         m.color.a = 0.6
    #         m.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
    #         arr.markers.append(m)
            
    #         # Trajectory visualization
    #         speed = math.sqrt(st.velocity[0]**2 + st.velocity[1]**2)
    #         if speed < self.min_velocity_threshold:
    #             continue
            
    #         predictions = self._predict_trajectory(st)
    #         if not predictions:
    #             continue
            
    #         # Trajectory line
    #         line = Marker()
    #         line.header = header
    #         line.header.frame_id = "base_link"
    #         line.ns = "trajectory"
    #         line.id = numeric_id  # ✅ FIX: Use numeric_id instead of tid
    #         line.type = Marker.LINE_STRIP
    #         line.action = Marker.ADD
    #         line.pose.orientation.w = 1.0
    #         line.scale.x = 0.05
            
    #         # Color by motion model
    #         if st.motion_model == "LINEAR":
    #             line.color.r, line.color.g, line.color.b = 0.0, 0.8, 1.0
    #         elif st.motion_model == "CURVED":
    #             line.color.r, line.color.g, line.color.b = 1.0, 0.0, 1.0
    #         else:
    #             line.color.r, line.color.g, line.color.b = 0.5, 0.5, 0.5
            
    #         line.color.a = 0.8
    #         line.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
            
    #         # Add points to trajectory
    #         start_point = Point()
    #         start_point.x, start_point.y = st.pos
    #         start_point.z = 0.1
    #         line.points.append(start_point)
            
    #         for pred_x, pred_y, confidence in predictions:
    #             p = Point()
    #             p.x, p.y = pred_x, pred_y
    #             p.z = 0.1
    #             line.points.append(p)
            
    #         arr.markers.append(line)
            
    #         # Confidence dots for predictions
    #         for i, (pred_x, pred_y, confidence) in enumerate(predictions):
    #             dot = Marker()
    #             dot.header = header
    #             dot.header.frame_id = "base_link"
    #             dot.ns = f"confidence_{numeric_id}"  # ✅ FIX: Use numeric_id in namespace
    #             dot.id = i
    #             dot.type = Marker.SPHERE
    #             dot.action = Marker.ADD
    #             dot.pose.position.x = pred_x
    #             dot.pose.position.y = pred_y
    #             dot.pose.position.z = 0.1
    #             dot.pose.orientation.w = 1.0
                
    #             # Size based on confidence
    #             dot.scale.x = dot.scale.y = dot.scale.z = 0.05 + 0.1 * confidence
                
    #             # Color based on confidence
    #             if confidence > 0.7:
    #                 dot.color.r, dot.color.g, dot.color.b = 0.0, 1.0, 0.0
    #             elif confidence > 0.4:
    #                 dot.color.r, dot.color.g, dot.color.b = 1.0, 1.0, 0.0
    #             else:
    #                 dot.color.r, dot.color.g, dot.color.b = 1.0, 0.0, 0.0
                
    #             dot.color.a = 0.7
    #             dot.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
    #             arr.markers.append(dot)
        
    #     # Delete old markers
    #     for tid in list(self.deleted_ids):
    #         # Convert to numeric for deletion
    #         if isinstance(tid, str):
    #             numeric_id = abs(hash(tid)) % 1000000
    #         else:
    #             numeric_id = int(tid)
            
    #         # Delete main marker
    #         m = Marker()
    #         m.header = header
    #         m.header.frame_id = "base_link"
    #         m.ns = "person"
    #         m.id = numeric_id
    #         m.action = Marker.DELETE
    #         arr.markers.append(m)
            
    #         # Delete trajectory marker
    #         m_traj = Marker()
    #         m_traj.header = header
    #         m_traj.header.frame_id = "base_link"
    #         m_traj.ns = "trajectory"
    #         m_traj.id = numeric_id
    #         m_traj.action = Marker.DELETE
    #         arr.markers.append(m_traj)
            
    #         # Note: Confidence dots will auto-expire via lifetime
            
    #         self.deleted_ids.remove(tid)
        
    #     self.marker_pub.publish(arr)

    def _publish_markers(self, header):
        """
        Publish markers: Explicit DELETE for old tracks + ADD cho tracks mới.
        """
        arr = MarkerArray()
        LIFETIME = rclpy.duration.Duration(seconds=self.timeout_sec + 0.5).to_msg()

        # 1. Xóa các track đã cũ (object ra khỏi khung hình)
        for tid in list(self.deleted_ids):
            if isinstance(tid, str):
                numeric_id = abs(hash(tid)) % 1000000
            else:
                numeric_id = int(tid)

            # Xóa Cylinder
            d1 = Marker()
            d1.header = header
            d1.header.frame_id = "base_link"
            d1.ns = "person"
            d1.id = numeric_id
            d1.action = Marker.DELETE
            arr.markers.append(d1)

            # Xóa Trajectory line
            d2 = Marker()
            d2.header = header
            d2.header.frame_id = "base_link"
            d2.ns = "trajectory"
            d2.id = numeric_id
            d2.action = Marker.DELETE
            arr.markers.append(d2)

            # Confidence dots sẽ tự biến mất do lifetime, hoặc có thể xóa thủ công
            # để chắc chắn RViz không bị lag
            for i in range(15):  # giả sử tối đa 15 dots
                d3 = Marker()
                d3.header = header
                d3.header.frame_id = "base_link"
                d3.ns = "confidence"
                d3.id = numeric_id * 100 + i
                d3.action = Marker.DELETE
                arr.markers.append(d3)

        self.deleted_ids.clear()

        # 2. ADD tất cả track hiện tại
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

            if isinstance(tid, str) and '_' in tid:
                m.color.r, m.color.g, m.color.b = 1.0, 0.0, 1.0  # Purple: occluded
            elif st.confidence_level == "LIDAR_VALIDATED":
                m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0  # Green
            elif st.confidence_level == "LIDAR_ENHANCED":
                m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0  # Yellow
            else:
                m.color.r, m.color.g, m.color.b = 1.0, 0.5, 0.0  # Orange
            m.color.a = 0.7
            m.lifetime = LIFETIME
            arr.markers.append(m)

            # --- Trajectory line (chỉ khi đang di chuyển) ---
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

            # --- Confidence dots ---
            for i, (pred_x, pred_y, confidence) in enumerate(predictions):
                dot = Marker()
                dot.header = header
                dot.header.frame_id = "base_link"
                dot.ns = "confidence"
                dot.id = numeric_id * 100 + i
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

        if len(arr.markers) > 0:
            self.marker_pub.publish(arr)

    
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
