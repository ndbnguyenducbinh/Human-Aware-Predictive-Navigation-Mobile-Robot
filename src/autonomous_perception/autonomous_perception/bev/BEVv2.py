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

#from object_detection_pkg.msg import PersonTrajectory
#from object_detection_pkg.msg import PersonTrajectoryArray

# Bằng:
from geometry_msgs.msg import PoseArray, Pose
from std_msgs.msg import Header

# Cách 1: Import rõ ràng tại đầu file
import tf2_geometry_msgs
from geometry_msgs.msg import Point


#tf_transformations
from scipy.spatial import cKDTree           # KD-tree
from sklearn.cluster import DBSCAN          # clustering
from rcl_interfaces.msg import SetParametersResult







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
                ('lidar_dist_tol',      1.5),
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

        # Dynamic reconfigure qua set_parameters_callback
        self.add_on_set_parameters_callback(self._on_param_change)

        self.get_logger().info("🚀 BEV v2 ready")

        # Motion prediction parameters
        self.declare_parameters(
            namespace='motion',
            parameters=[
                ('prediction_horizon', 3.0),     # dự đoán 3 giây
                ('min_velocity_threshold', 0.1), # 10cm/s
                ('max_history_length', 10),      # giữ 10 frames lịch sử
                ('prediction_interval', 0.2),    # dự đoán mỗi 200ms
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
        
        # Publisher cho trajectory prediction
        # Publisher cho trajectory prediction
        self.trajectory_pub = self.create_publisher(
            PoseArray, '/person_trajectories', 10  # Thay PersonTrajectoryArray bằng PoseArray
        )


    def _update_motion_state(self, track_id: int, current_pos: Tuple[float, float], 
                           timestamp: float) -> TrackState:
        """Cập nhật motion state cho track"""
        
        if track_id in self.active_tracks:
            track = self.active_tracks[track_id]
            
            # Thêm vị trí mới vào lịch sử
            track.position_history.append((current_pos[0], current_pos[1], timestamp))
            
            # Giới hạn độ dài lịch sử
            if len(track.position_history) > self.max_history_length:
                track.position_history.pop(0)
                
            # Tính vận tốc và gia tốc
            track.velocity = self._calculate_velocity(track.position_history)
            track.acceleration = self._calculate_acceleration(track.position_history)
            track.motion_model = self._classify_motion(track.velocity, track.acceleration)
            track.prediction_confidence = self._calculate_prediction_confidence(track)
            
            # Cập nhật vị trí hiện tại
            track.pos = current_pos
            track.last_update = timestamp
            
        else:
            # Track mới - khởi tạo
            track = TrackState(
                pos=current_pos,
                radius=0.3,  # default
                confidence_level="CAMERA_ONLY",
                last_update=timestamp,
                position_history=[(current_pos[0], current_pos[1], timestamp)],
                velocity=(0.0, 0.0),
                acceleration=(0.0, 0.0),
                motion_model="STOPPED",
                prediction_confidence=0.5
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
            # gia tốc max cho phép là 2m/s 
            ax = min(ax, 2.0)
            ay = min(ay, 2.0)
            # gia tốc min cho phép là -2m/s 
            ax = max(ax, -2.0)
            ay = max(ay, -2.0)
            return (ax, ay)
        return (0.0, 0.0)

    def _classify_motion(self, velocity: Tuple[float, float], 
                        acceleration: Tuple[float, float]) -> str:
        """Phân loại pattern chuyển động"""
        speed = math.sqrt(velocity[0]**2 + velocity[1]**2)
        accel_mag = math.sqrt(acceleration[0]**2 + acceleration[1]**2)
        
        if speed < self.min_velocity_threshold:
            return "STOPPED"
        elif accel_mag < 1:  # gia tốc thấp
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
        
        # Confidence cao khi variance thấp
        total_var = vx_var + vy_var
        confidence = max(0.2, min(0.95, 1.0 / (1.0 + total_var * 10)))
        
        return confidence

    def _predict_trajectory(self, track: TrackState) -> List[Tuple[float, float, float]]:
        """Dự đoán quỹ đạo trong tương lai"""
        predictions = []
        
        if track.motion_model == "STOPPED":
            # Người đứng yên - dự đoán ở vị trí hiện tại với noise
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = i * self.prediction_interval
                # Thêm noise nhỏ do uncertainty
                noise_x = np.random.normal(0, 0.05)  # 5cm std
                noise_y = np.random.normal(0, 0.05)
                pred_x = track.pos[0] + noise_x
                pred_y = track.pos[1] + noise_y
                confidence = track.prediction_confidence * (1.0 - t/self.prediction_horizon)
                predictions.append((pred_x, pred_y, max(0.1, confidence)))
                
        elif track.motion_model == "LINEAR":
            # Chuyển động thẳng đều
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = i * self.prediction_interval
                pred_x = track.pos[0] + track.velocity[0] * t
                pred_y = track.pos[1] + track.velocity[1] * t
                
                # Confidence giảm theo thời gian
                confidence = track.prediction_confidence * (1.0 - 0.3*t/self.prediction_horizon)
                predictions.append((pred_x, pred_y, max(0.1, confidence)))
                
        elif track.motion_model == "CURVED":
            # Chuyển động có gia tốc
            for i in range(int(self.prediction_horizon / self.prediction_interval)):
                t = i * self.prediction_interval
                pred_x = (track.pos[0] + track.velocity[0] * t + 
                         0.5 * track.acceleration[0] * t**2)
                pred_y = (track.pos[1] + track.velocity[1] * t + 
                         0.5 * track.acceleration[1] * t**2)
                
                # Confidence giảm nhanh hơn với curved motion
                confidence = track.prediction_confidence * (1.0 - 0.5*t/self.prediction_horizon)
                predictions.append((pred_x, pred_y, max(0.1, confidence)))
        
        return predictions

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
            [depth_sub, det_sub], 20, 0.03)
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

    # LiDAR -> KD-tree
    def lidar_cb(self, scan: LaserScan):
        angles = scan.angle_min + np.arange(len(scan.ranges))*scan.angle_increment
        ranges = np.array(scan.ranges)
        mask   = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        ranges, angles = ranges[mask], angles[mask]
        
        # Tạo điểm trong khung scan
        xs = ranges*np.cos(angles)
        ys = ranges*np.sin(angles)
        
        # Transform tất cả điểm từ lidar frame sang base_link frame
        points_base_link = []
        try:
            # Lấy transform từ lidar frame sang base_link
            trans = self.tf_buffer.lookup_transform(
                "base_link", 
                scan.header.frame_id,
                scan.header.stamp,
                Duration(seconds=0.1)
            )
            
            # Áp dụng transform cho mỗi điểm
            for i in range(len(xs)):
                p = PointStamped()
                p.header.frame_id = scan.header.frame_id
                p.header.stamp = scan.header.stamp
                p.point.x = xs[i]  # Thứ tự phụ thuộc vào định nghĩa trục của LiDAR
                p.point.y = ys[i]
                p.point.z = 0.0
                
                # Transform điểm
                p_base = self.tf_buffer.transform(p, "base_link", Duration(seconds=0.1))
                points_base_link.append([p_base.point.x, p_base.point.y])
            
            if points_base_link:
                self.lidar_xy = np.array(points_base_link)
                self.kd_tree = cKDTree(self.lidar_xy)
                #self.get_logger().info(f"Đã cập nhật KD-tree với {len(points_base_link)} điểm LiDAR")
            
        except Exception as e:
            self.get_logger().warn(f"Không thể transform LiDAR scan: {str(e)}")
            
        self.latest_lidar_stamp = scan.header.stamp

    # Đồng bộ depth+detection
    def synced_cb(self, depth_msg: Image, det_msg: Detection2DArray):
        if self.K is None:
            self.get_logger().warn("Waiting for CameraInfo")
            return

        depth = self._depth_to_np(depth_msg)
        if depth is None:
            return

        # Xử lý từng detection
        curr_stamp = self.get_clock().now().nanoseconds/1e9
        for det in det_msg.detections:
            if not self._is_person(det):
                continue

            result = self._extract(det)
            if result[0] is None:  # Skip if extraction failed
                continue

            track_id, (cx_px, cy_px, w_px, h_px), score = self._extract(det)
            roi = self._roi_depth(depth, cx_px, cy_px, w_px, h_px)
            if roi is None:
                continue
            clean = self._filter_depth(roi)
            if clean is None:
                continue

            dist = float(np.median(clean))
            phi  = math.atan((cx_px-self.cx)/self.fx)
            radius = self._bbox_radius(w_px, dist)
            print(f"phi: {phi}")

            # Camera→base_link bằng tf2
            base_xy = self._camera_to_base(dist, phi, depth_msg.header.stamp)
            if base_xy is None:
                continue

            #print(f"base_xy: {base_xy}")

            # LiDAR fusion
            fused_xy, level = self._lidar_fusion(base_xy, phi, dist)

            #print(f"fused_xy: {fused_xy}")
            # Cập nhật track
            # self.active_tracks[track_id] = TrackState(
            #     pos=fused_xy, radius=radius,
            #     confidence_level=level, last_update=curr_stamp)
            
            self.active_tracks[track_id] = self._update_motion_state(
            track_id, fused_xy, curr_stamp
        )
        
            # Cập nhật các thuộc tính khác
            self.active_tracks[track_id].radius = radius
            self.active_tracks[track_id].confidence_level = level

            self.get_logger().info(
                        f"👤 ID {track_id:>3} | Dist:{dist:.2f} m | "
                        f"φ:{math.degrees(phi):>+6.1f}° | "
                        f"Pos:({fused_xy[0]:>+5.2f},{fused_xy[1]:>+5.2f}) | "
                        f"R:{radius:.2f} m | {level}"
                    )

        # Loại các track đã timeout
        self._prune_tracks(curr_stamp)

        # Cập nhật BEV grid (incremental)
        self._update_grid_incremental()

        # Publish
        self._publish_grid(depth_msg.header)
        self._publish_markers(depth_msg.header)
        self._publish_trajectories(depth_msg.header)

    def _publish_trajectories(self, header):
        """Publish predicted trajectories using PoseArray"""
        msg = PoseArray()
        msg.header = header
        msg.header.frame_id = "base_link"
        
        for track_id, track in self.active_tracks.items():
            # Dự đoán trajectory
            predictions = self._predict_trajectory(track)
            
            # Thêm vị trí hiện tại
            current_pose = Pose()
            current_pose.position.x = track.pos[0]
            current_pose.position.y = track.pos[1]
            current_pose.position.z = 0.0
            
            # Orientation có thể dựa trên hướng velocity
            if track.velocity[0] != 0 or track.velocity[1] != 0:
                yaw = math.atan2(track.velocity[1], track.velocity[0])
                # Chuyển yaw thành quaternion (simplified, chỉ rotation quanh z-axis)
                current_pose.orientation.z = math.sin(yaw / 2.0)
                current_pose.orientation.w = math.cos(yaw / 2.0)
            else:
                current_pose.orientation.w = 1.0
                
            msg.poses.append(current_pose)
            
            # Thêm các điểm dự đoán
            for pred_x, pred_y, confidence in predictions:
                pred_pose = Pose()
                pred_pose.position.x = pred_x
                pred_pose.position.y = pred_y
                pred_pose.position.z = 0.0
                
                # Orientation giữ nguyên hướng của velocity
                pred_pose.orientation = current_pose.orientation
                
                msg.poses.append(pred_pose)

            speed = math.sqrt(track.velocity[0]**2 + track.velocity[1]**2)
            if speed > self.min_velocity_threshold:
                self.get_logger().info(
                    f"📊 Trajectory ID:{track_id:>3} | "
                    f"Model:{track.motion_model:<8} | "
                    f"Speed:{speed:.2f} m/s | "
                    f"Direction:{math.degrees(math.atan2(track.velocity[1], track.velocity[0])):.1f}° | "
                    f"Confidence:{track.prediction_confidence:.2f} | "
                    f"Predictions:{len(predictions)}"
                )
        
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
        tid = int(det.id) if det.id else hash(det)
        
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

    # ── LiDAR fusion ──
    def _lidar_fusion(self, base_xy, phi, dist):
        if self.kd_tree is None:
            #self.get_logger().info("Không tìm thấy điểm LiDAR")
            return base_xy, "CAMERA_ONLY"
            
        
        # Query KD-tree theo bán kính
        idx = self.kd_tree.query_ball_point(base_xy, r=self.lidar_dist_tol)
        if not idx:
            #self.get_logger().info("Không tìm thấy điểm LiDAR trong bán kính")
            return base_xy, "CAMERA_ONLY"
        pts = self.lidar_xy[idx]
        #self.get_logger().info(f"Tìm thấy {len(pts)} điểm LiDAR trong bán kính")

        
        # if self.kd_tree is None:
        #     return base_xy, "CAMERA_ONLY"
            
        # # Debug: In tất cả điểm LiDAR gần
        # idx = self.kd_tree.query_ball_point(base_xy, r=self.lidar_dist_tol)
        # if not idx:
        #     self.get_logger().info(f"❌ Không tìm thấy LiDAR points trong bán kính {self.lidar_dist_tol}m quanh {base_xy}")
            
        #     # Debug: Tìm điểm gần nhất
        #     distances, nearest_idx = self.kd_tree.query(base_xy, k=5)
        #     nearest_points = self.lidar_xy[nearest_idx]
        #     self.get_logger().info(f"🔍 5 điểm LiDAR gần nhất:")
        #     for i, (point, dist_to_point) in enumerate(zip(nearest_points, distances)):
        #         angle = math.degrees(math.atan2(point[1], point[0]))
        #         self.get_logger().info(f"   Point {i}: {point} | Distance: {dist_to_point:.2f}m | Angle: {angle:.1f}°")
            
        #     return base_xy, "CAMERA_ONLY"
        
        # pts = self.lidar_xy[idx]
        # self.get_logger().info(f"✅ Tìm thấy {len(pts)} điểm LiDAR trong bán kính {self.lidar_dist_tol}m")
        
        # # Debug: Kiểm tra angle filtering
        # angles = np.arctan2(pts[:,1], pts[:,0])
        # camera_angle = phi  # Camera angle
        # expected_lidar_angle = -phi  # Expected LiDAR angle (nếu convention khác)
        
        # self.get_logger().info(f"🎯 Camera angle: {math.degrees(phi):.1f}°")
        # self.get_logger().info(f"🎯 Expected LiDAR angle: {math.degrees(expected_lidar_angle):.1f}°")
        # self.get_logger().info(f"🎯 Actual LiDAR angles: {[math.degrees(a) for a in angles]}")
        
        # # Test cả 2 convention
        # pts_v1 = pts[np.abs(angles - (-phi)) < self.lidar_angle_tol]  # Current
        # pts_v2 = pts[np.abs(angles - phi) < self.lidar_angle_tol]     # Alternative
        
        # self.get_logger().info(f"📐 Points matching convention 1 (-phi): {len(pts_v1)}")
        # self.get_logger().info(f"📐 Points matching convention 2 (+phi): {len(pts_v2)}")
        
        # # Chọn convention có nhiều points hơn
        # if len(pts_v2) > len(pts_v1):
        #     pts = pts_v2
        #     self.get_logger().info("✅ Using convention 2 (+phi)")
        # else:
        #     pts = pts_v1
        #     self.get_logger().info("✅ Using convention 1 (-phi)")

        # Loc theo góc
        angles = np.arctan2(pts[:,1], pts[:,0])
        pts = pts[np.abs(angles - (-phi)) < self.lidar_angle_tol]
        #self.get_logger().info(f"Tìm thấy {len(pts)} điểm LiDAR trong góc")

        if len(pts)==0:
            return base_xy, "CAMERA_ONLY"
        if len(pts)==1:
            fused = 0.7*pts[0] + 0.3*np.array(base_xy)
            return tuple(fused), "LIDAR_ENHANCED"
        # DBSCAN cluster
        labels = DBSCAN(eps=0.3, min_samples=3).fit_predict(pts)
        # lấy cluster lớn nhất
        best = max(set(labels)-{-1}, key=lambda l: np.sum(labels==l), default=None)
        if best is None:
            center = pts.mean(axis=0)
        else:
            center = pts[labels==best].mean(axis=0)
        return tuple(center), "LIDAR_VALIDATED"

    # ── Track timeout ──
    def _prune_tracks(self, now):
        to_del = [tid for tid, st in self.active_tracks.items()
                  if (now-st.last_update) > self.timeout_sec]
        for tid in to_del:
            self._erase_circle(self.active_tracks[tid])
            del self.active_tracks[tid]
            self.deleted_ids.add(tid)   # đánh dấu để phát DELETE marker


    # ── Incremental grid ──
    def _erase_circle(self, st: TrackState):
        # huỷ các cell circle → 0
        self._draw_circle(st.pos, st.radius, value=0)

    def _update_grid_incremental(self):
        self.grid.fill(0)  # đơn giản: vẽ lại toàn bộ (có thể tối ưu thêm)
        for st in self.active_tracks.values():
            self._draw_circle(st.pos, st.radius, value=100)

    def _draw_circle(self, pos, radius, value):
        gx = int(self.robot_center[0] + pos[0]/self.bev_resolution)
        gy = int(self.robot_center[1] + pos[1]/self.bev_resolution)
        gr = int(radius/self.bev_resolution)
        for dx in range(-gr, gr+1):
            dy_max = int(math.sqrt(gr*gr-dx*dx))
            for dy in range(-dy_max, dy_max+1):
                x = gx+dx; y = gy+dy
                if 0<=x<self.bev_cells and 0<=y<self.bev_cells:
                    self.grid[y, x] = value

    # ── Publish ──
    def _publish_grid(self, header):
        msg = OccupancyGrid()
        msg.header = header
        msg.header.frame_id = "base_link"
        msg.info.resolution = self.bev_resolution
        msg.info.width  = self.bev_cells
        msg.info.height = self.bev_cells
        msg.info.origin.position.x = -self.bev_size/2
        msg.info.origin.position.y = -self.bev_size/2
        msg.info.origin.orientation.w = 1.0
        # lưới uint8 cần ép sang int8 list
        msg.data = np.flipud(self.grid).flatten().astype(np.int8).tolist()
        self.grid_pub.publish(msg)

    def _publish_markers(self, header):
        arr = MarkerArray()
        for tid, st in self.active_tracks.items():
            m = Marker()
            m.header = header; m.header.frame_id = "base_link"
            m.ns = "person"; m.id = tid
            m.type = Marker.CYLINDER; m.action = Marker.MODIFY
            m.pose.position.x, m.pose.position.y = st.pos
            m.pose.position.z = 0.85; m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = st.radius*2; m.scale.z = 1.7
            if st.confidence_level == "LIDAR_VALIDATED":
                m.color.r, m.color.g, m.color.b = 0.0, 1.0, 0.0
            elif st.confidence_level == "LIDAR_ENHANCED":
                m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
            else:
                m.color.r, m.color.g, m.color.b = 1.0, 0.5, 0.0
            m.color.a = 0.6
            m.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
            arr.markers.append(m)

            speed = math.sqrt(st.velocity[0]**2 + st.velocity[1]**2)
            if speed < self.min_velocity_threshold:
                continue
                
            # Dự đoán quỹ đạo
            predictions = self._predict_trajectory(st)
            
            if not predictions:
                continue
                
            # 1. Hiển thị đường quỹ đạo
            line = Marker()
            line.header = header
            line.header.frame_id = "base_link"
            line.ns = "trajectory"
            line.id = tid
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.05  # Độ dày đường quỹ đạo
            
            # Màu theo mô hình chuyển động
            if st.motion_model == "LINEAR":
                line.color.r, line.color.g, line.color.b = 0.0, 0.8, 1.0  # Xanh dương
            elif st.motion_model == "CURVED": 
                line.color.r, line.color.g, line.color.b = 1.0, 0.0, 1.0  # Tím
            else:
                line.color.r, line.color.g, line.color.b = 0.5, 0.5, 0.5  # Xám
                
            line.color.a = 0.8
            line.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
            
            # Điểm hiện tại
            from geometry_msgs.msg import Point  # Sử dụng Point của ROS
            start_point = Point()
            start_point.x, start_point.y = st.pos
            start_point.z = 0.1  # Hơi cao hơn mặt đất
            line.points.append(start_point)
            
            # Các điểm dự đoán
            for pred_x, pred_y, confidence in predictions:
                p = Point()
                p.x, p.y = pred_x, pred_y
                p.z = 0.1
                line.points.append(p)
                
            arr.markers.append(line)
            
            # 2. Hiển thị độ tin cậy dự đoán bằng các chấm
            for i, (pred_x, pred_y, confidence) in enumerate(predictions):
                dot = Marker()
                dot.header = header
                dot.header.frame_id = "base_link"
                dot.ns = f"confidence_{tid}"
                dot.id = i
                dot.type = Marker.SPHERE
                dot.action = Marker.ADD
                dot.pose.position.x = pred_x
                dot.pose.position.y = pred_y
                dot.pose.position.z = 0.1
                dot.pose.orientation.w = 1.0
                
                # Kích thước thể hiện độ tin cậy
                dot.scale.x = dot.scale.y = dot.scale.z = 0.05 + 0.1 * confidence
                
                # Màu theo độ tin cậy (từ đỏ->vàng->xanh)
                if confidence > 0.7:
                    dot.color.r, dot.color.g, dot.color.b = 0.0, 1.0, 0.0  # Xanh lá
                elif confidence > 0.4:
                    dot.color.r, dot.color.g, dot.color.b = 1.0, 1.0, 0.0  # Vàng
                else:
                    dot.color.r, dot.color.g, dot.color.b = 1.0, 0.0, 0.0  # Đỏ
                    
                dot.color.a = 0.7
                dot.lifetime = rclpy.duration.Duration(seconds=2).to_msg()
                arr.markers.append(dot)
                
        for tid in list(self.deleted_ids):
            m = Marker()
            m.header = header
            m.header.frame_id = "base_link"
            m.ns  = "person"
            m.id  = tid
            m.action = Marker.DELETE
            arr.markers.append(m)
            self.deleted_ids.remove(tid)

        # Publish all markers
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

