#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 Node: Direct RGB-D Detection to BEV Conversion
====================================================

Based on discussion pipeline:
• Input: Detection2DArray + Depth Image + LiDAR Scan
• Output: BEV Occupancy Grid với circular person representation
• Key Features: Camera offset handling, LiDAR fusion, tracking preservation

Engineer: Senior Software Engineer
Project: Indoor Robot Navigation - BEV Pipeline
"""

import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import time
import math

# ROS Messages
from sensor_msgs.msg import Image, CameraInfo, LaserScan
from vision_msgs.msg import Detection2DArray
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
import message_filters

# ────────────────────────────────────────────────────────────────────────────
@dataclass
class PersonDetection:
    """Data structure for person detection in BEV"""
    track_id: int
    distance: float              # meters from camera
    phi_angle: float            # radians (-π/2 to π/2)
    circle_radius: float        # meters
    position_camera: Tuple[float, float]  # (x, y) in camera frame
    position_robot: Tuple[float, float]   # (x, y) in robot frame
    confidence_level: str       # "CAMERA_ONLY", "LIDAR_ENHANCED", "LIDAR_VALIDATED"
    bbox_confidence: float      # Original YOLO confidence
    timestamp: float

# ────────────────────────────────────────────────────────────────────────────
class BEVTransform(Node):
    def __init__(self):
        super().__init__("bev_transform")
        
        # ═══════════ CONFIGURATION ═══════════
        self.bridge = CvBridge()
        
        # Camera parameters
        self.K = None
        self.fx = self.fy = None
        self.cx = self.cy = None
        
        # Robot configuration  
        self.camera_offset = np.array([0.0, 0.30])  # 30cm forward offset
        
        # BEV Grid configuration
        self.bev_size = 20.0        # 20m x 20m coverage
        self.bev_resolution = 0.1   # 10cm per cell
        self.bev_cells = int(self.bev_size / self.bev_resolution)  # 200x200
        self.robot_center = (self.bev_cells // 2, self.bev_cells // 2)  # (100, 100)
        
        # Detection parameters
        self.min_roi_size = 4       # minimum ROI size
        self.min_valid_depths = 30  # minimum valid depth points
        self.depth_band_tolerance = 0.30  # ±30cm around median
        
        # LiDAR fusion parameters
        self.lidar_angle_tolerance = 0.2    # radians (~11 degrees)
        self.lidar_distance_tolerance = 0.5  # meters
        
        # Data storage
        self.current_detections: Dict[int, PersonDetection] = {}
        self.bev_grid = np.zeros((self.bev_cells, self.bev_cells), dtype=np.int32)
        self.latest_lidar_scan = None
        
        # ═══════════ ROS INTERFACES ═══════════
        self.setup_subscriptions()
        self.setup_publishers()
        
        self.get_logger().info("🚀 BEV Transform Node initialized")
        self.get_logger().info(f"📊 BEV Grid: {self.bev_cells}x{self.bev_cells} cells, {self.bev_resolution}m resolution")

    def setup_subscriptions(self):
        """Setup ROS subscriptions với proper QoS"""
        
        # Camera Info (reliable, low frequency)
        self.create_subscription(
            CameraInfo, '/camera/depth/camera_info', 
            self.camera_info_callback, 10
        )
        
        # LiDAR subscription (best effort, high frequency)
        qos_lidar = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.QoSReliabilityPolicy.BEST_EFFORT
        )
        self.create_subscription(
            LaserScan, '/scan_lidar',
            self.lidar_callback, qos_lidar
        )
        
        # Synchronized depth + detection subscription
        qos_depth = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.QoSReliabilityPolicy.BEST_EFFORT
        )
        qos_detection = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.QoSReliabilityPolicy.RELIABLE
        )
        
        self.depth_sub = message_filters.Subscriber(
            self, Image, '/camera/depth/image_raw', qos_profile=qos_depth
        )
        self.detection_sub = message_filters.Subscriber(
            self, Detection2DArray, '/object_tracking/detections', qos_profile=qos_detection
        )
        
        # Synchronization (30ms tolerance for real-time performance)
        self.synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.depth_sub, self.detection_sub], 
            queue_size=20, slop=0.03
        )
        self.synchronizer.registerCallback(self.synchronized_callback)

    def setup_publishers(self):
        """Setup ROS publishers"""
        
        # BEV Occupancy Grid
        self.bev_grid_pub = self.create_publisher(
            OccupancyGrid, '/bev_occupancy_grid', 10
        )
        
        # Visualization markers (circles)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/bev_person_circles', 10
        )
        
        # Debug: Enhanced detection data (custom message would be better)
        # For now, use terminal logging

    # ═══════════ CALLBACK FUNCTIONS ═══════════
    
    def camera_info_callback(self, msg: CameraInfo):
        """Process camera calibration data"""
        if self.K is None:  # Only log first time
            self.K = np.array(msg.k, dtype=float).reshape(3, 3)
            self.fx, self.fy = self.K[0, 0], self.K[1, 1]
            self.cx, self.cy = self.K[0, 2], self.K[1, 2]
            self.get_logger().info(f"📷 Camera calibration: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}")

    def lidar_callback(self, msg: LaserScan):
        """Store latest LiDAR scan for fusion"""
        self.latest_lidar_scan = msg
        # Note: We store the full scan, not processing here to avoid latency

    def synchronized_callback(self, depth_msg: Image, detection_msg: Detection2DArray):
        """Main processing pipeline"""
        
        if self.K is None:
            self.get_logger().warn("⚠️  Camera calibration not ready")
            return
            
        start_time = time.time()
        
        # Step 1: Convert depth image
        depth_img = self.depth_to_numpy(depth_msg)
        if depth_img is None:
            return
            
        # Step 2: Process each person detection
        current_frame_detections = {}
        
        for detection in detection_msg.detections:
            # Filter for person class only
            if not self.is_person_detection(detection):
                continue
                
            # Extract detection parameters
            detection_params = self.extract_detection_params(detection)
            if detection_params is None:
                continue
                
            track_id, bbox_params, bbox_confidence = detection_params
            
            # Process this person detection
            person_detection = self.process_person_detection(
                bbox_params, bbox_confidence, depth_img, track_id
            )
            
            if person_detection is not None:
                current_frame_detections[track_id] = person_detection
        
        # Step 3: Update global state
        self.current_detections = current_frame_detections
        
        # Step 4: Generate BEV grid
        self.generate_bev_grid()
        
        # Step 5: Publish results
        self.publish_results(depth_msg.header)
        
        # Performance monitoring
        processing_time = (time.time() - start_time) * 1000
        if len(current_frame_detections) > 0:
            self.get_logger().info(
                f"🎯 Processed {len(current_frame_detections)} people in {processing_time:.1f}ms"
            )

    # ═══════════ DETECTION PROCESSING ═══════════
    
    def is_person_detection(self, detection) -> bool:
        """Check if detection is a person"""
        try:
            label = detection.results[0].hypothesis.class_id
            return label == "person"
        except (IndexError, AttributeError):
            return False

    def extract_detection_params(self, detection) -> Optional[Tuple]:
        """Extract detection parameters safely"""
        try:
            # Track ID
            track_id = self.extract_track_id(detection)
            
            # Bounding box center
            if hasattr(detection.bbox.center, "x"):
                cx_px = detection.bbox.center.x
                cy_px = detection.bbox.center.y
            elif hasattr(detection.bbox.center, "position"):
                cx_px = detection.bbox.center.position.x
                cy_px = detection.bbox.center.position.y
            else:
                return None
                
            # Bounding box size
            w_px = detection.bbox.size_x
            h_px = detection.bbox.size_y
            
            # Original confidence
            bbox_confidence = detection.results[0].hypothesis.score
            
            bbox_params = (cx_px, cy_px, w_px, h_px)
            return track_id, bbox_params, bbox_confidence
            
        except (AttributeError, IndexError):
            return None

    def extract_track_id(self, detection) -> int:
        """Robust track ID extraction"""
        # Same as original code
        if hasattr(detection, "id") and detection.id != 0:
            try:
                return int(detection.id)
            except ValueError:
                try:
                    return int(float(detection.id))
                except:
                    pass
                    
        if hasattr(detection, "tracking_id") and detection.tracking_id != 0:
            return int(detection.tracking_id)
            
        try:
            return int(detection.results[0].hypothesis.id)
        except Exception:
            # Fallback to hash
            try:
                if hasattr(detection.bbox.center, "x"):
                    return int(abs(hash((detection.bbox.center.x, detection.bbox.center.y))) % 10000)
                else:
                    return int(abs(hash(time.time())) % 10000)
            except:
                return int(abs(hash(time.time())) % 10000)

    def process_person_detection(self, bbox_params, bbox_confidence, depth_img, track_id) -> Optional[PersonDetection]:
        """Complete person detection processing pipeline"""
        
        cx_px, cy_px, w_px, h_px = bbox_params
        
        # Step 1: ROI Extraction
        roi_result = self.extract_depth_roi(cx_px, cy_px, w_px, h_px, depth_img)
        if roi_result is None:
            return None
        x0, y0, depth_roi = roi_result
        
        # Step 2: Depth Filtering
        clean_depths = self.filter_depth_data(depth_roi)
        if clean_depths is None:
            return None
            
        # Step 3: Distance & Angle Calculation
        distance = np.median(clean_depths)
        phi_angle = self.calculate_phi_angle(cx_px)
        circle_radius = self.estimate_circle_radius(w_px, distance)
        
        # Step 4: Camera Frame Position
        x_camera, y_camera = self.polar_to_cartesian(distance, phi_angle)
        
        # Step 5: Robot Frame Position (account for camera offset)
        x_robot, y_robot = self.camera_to_robot_frame(x_camera, y_camera)
        
        # Step 6: LiDAR Fusion
        enhanced_position, confidence_level = self.fuse_with_lidar(
            (x_robot, y_robot), phi_angle, distance
        )
        
        # Create detection object
        person_detection = PersonDetection(
            track_id=track_id,
            distance=distance,
            phi_angle=phi_angle,
            circle_radius=circle_radius,
            position_camera=(x_camera, y_camera),
            position_robot=enhanced_position,
            confidence_level=confidence_level,
            bbox_confidence=bbox_confidence,
            timestamp=time.time()
        )
        
        # Debug logging
        self.get_logger().info(
            f"👤 ID {track_id:>3} | Dist:{distance:.2f}m | Angle:{math.degrees(phi_angle):>+5.1f}° | "
            f"Robot:({enhanced_position[0]:>+5.2f},{enhanced_position[1]:>+5.2f}) | R:{circle_radius:.2f}m | {confidence_level}"
        )
        
        return person_detection

    # ═══════════ CORE PROCESSING FUNCTIONS ═══════════
    
    def extract_depth_roi(self, cx_px, cy_px, w_px, h_px, depth_img) -> Optional[Tuple]:
        """Extract ROI from depth image with bounds checking"""
        
        x0 = max(0, int(cx_px - w_px / 2))
        x1 = min(depth_img.shape[1] - 1, int(cx_px + w_px / 2))
        y0 = max(0, int(cy_px - h_px / 2))
        y1 = min(depth_img.shape[0] - 1, int(cy_px + h_px / 2))
        
        if (x1 - x0) < self.min_roi_size or (y1 - y0) < self.min_roi_size:
            return None
            
        depth_roi = depth_img[y0:y1, x0:x1]
        return x0, y0, depth_roi

    def filter_depth_data(self, depth_roi) -> Optional[np.ndarray]:
        """Filter and clean depth data"""
        
        # Remove invalid depths
        valid_mask = np.isfinite(depth_roi) & (depth_roi > 0.1)
        valid_depths = depth_roi[valid_mask]
        
        if valid_depths.size < self.min_valid_depths:
            return None
            
        # Statistical filtering - keep points near median
        median_depth = np.median(valid_depths)
        band_mask = np.abs(valid_depths - median_depth) < self.depth_band_tolerance
        clean_depths = valid_depths[band_mask]
        
        if clean_depths.size < self.min_valid_depths:
            return None
            
        return clean_depths

    def calculate_phi_angle(self, cx_px) -> float:
        """Calculate angle using trigonometric approach (IMPROVED)"""
        # Note: Using trigonometric instead of linear for better accuracy at FOV edges
        normalized_x = (cx_px - self.cx) / self.fx
        phi_rad = np.arctan(normalized_x)
        return phi_rad

    def estimate_circle_radius(self, w_px, distance) -> float:
        """Estimate person circle radius from bbox width (NEW APPROACH)"""
        # Note: Using bbox width instead of fixed 0.3m for better accuracy
        angular_width = w_px / self.fx
        real_width = distance * angular_width
        radius = real_width / 2
        
        # Constrain to realistic human dimensions
        radius_clipped = np.clip(radius, 0.15, 0.40)  # 30cm to 80cm diameter
        return radius_clipped

    def polar_to_cartesian(self, distance, phi_angle) -> Tuple[float, float]:
        """Convert polar coordinates to cartesian"""
        x = distance * np.sin(phi_angle)
        y = distance * np.cos(phi_angle)
        return x, y

    def camera_to_robot_frame(self, x_camera, y_camera) -> Tuple[float, float]:
        """Transform from camera frame to robot frame (CAMERA OFFSET HANDLING)"""
        # Note: Added 30cm camera offset as discussed
        x_robot = x_camera + self.camera_offset[0]
        y_robot = y_camera + self.camera_offset[1]
        return x_robot, y_robot

    def fuse_with_lidar(self, robot_position, phi_angle, distance) -> Tuple[Tuple[float, float], str]:
        """Fuse camera detection with LiDAR data (NEW LIDAR FUSION)"""
        
        if self.latest_lidar_scan is None:
            return robot_position, "CAMERA_ONLY"
            
        # Find LiDAR points near expected position
        matching_points = self.find_matching_lidar_points(phi_angle, distance)
        
        if len(matching_points) == 0:
            # Note: No LiDAR confirmation, but not necessarily wrong due to height mismatch
            return robot_position, "CAMERA_ONLY"
        elif len(matching_points) == 1:
            # Single LiDAR point - weighted fusion
            lidar_x, lidar_y = matching_points[0]
            fused_x = 0.7 * lidar_x + 0.3 * robot_position[0]
            fused_y = 0.7 * lidar_y + 0.3 * robot_position[1]
            return (fused_x, fused_y), "LIDAR_ENHANCED"
        else:
            # Multiple points - use cluster center
            lidar_positions = np.array(matching_points)
            cluster_center = np.mean(lidar_positions, axis=0)
            return tuple(cluster_center), "LIDAR_VALIDATED"

    def find_matching_lidar_points(self, expected_phi, expected_distance) -> List[Tuple[float, float]]:
        """Find LiDAR points matching camera detection"""
        
        if self.latest_lidar_scan is None:
            return []
            
        matching_points = []
        scan = self.latest_lidar_scan
        
        for i, range_val in enumerate(scan.ranges):
            if not (scan.range_min <= range_val <= scan.range_max):
                continue
                
            # LiDAR angle for this beam
            lidar_angle = scan.angle_min + i * scan.angle_increment
            
            # Check if this point matches our expected detection
            angle_diff = abs(lidar_angle - expected_phi)
            distance_diff = abs(range_val - expected_distance)
            
            if (angle_diff < self.lidar_angle_tolerance and 
                distance_diff < self.lidar_distance_tolerance):
                
                # Convert to cartesian coordinates
                lidar_x = range_val * np.sin(lidar_angle)
                lidar_y = range_val * np.cos(lidar_angle)
                matching_points.append((lidar_x, lidar_y))
        
        return matching_points

    # ═══════════ BEV GRID GENERATION ═══════════
    
    def generate_bev_grid(self):
        """Generate BEV occupancy grid from current detections"""
        
        # Clear previous grid
        self.bev_grid.fill(0)  # 0 = free space
        
        # Add each person as circular occupancy
        for track_id, detection in self.current_detections.items():
            self.add_circle_to_grid(detection)

    def add_circle_to_grid(self, detection: PersonDetection):
        """Add circular occupancy for person"""
        
        x_robot, y_robot = detection.position_robot
        radius = detection.circle_radius
        
        # Convert to grid coordinates
        grid_x = int(self.robot_center[0] + x_robot / self.bev_resolution)
        grid_y = int(self.robot_center[1] + y_robot / self.bev_resolution)
        grid_radius = int(radius / self.bev_resolution)
        
        # Draw filled circle
        for dx in range(-grid_radius, grid_radius + 1):
            for dy in range(-grid_radius, grid_radius + 1):
                if dx*dx + dy*dy <= grid_radius*grid_radius:
                    gx, gy = grid_x + dx, grid_y + dy
                    if 0 <= gx < self.bev_cells and 0 <= gy < self.bev_cells:
                        self.bev_grid[gy, gx] = detection.track_id  # Store track_id (positive = occupied)

    # ═══════════ PUBLISHING FUNCTIONS ═══════════
    
    def publish_results(self, header):
        """Publish BEV grid and visualization markers"""
        
        # Publish occupancy grid
        self.publish_occupancy_grid(header)
        
        # Publish visualization markers
        self.publish_visualization_markers(header)

    def publish_occupancy_grid(self, header):
        """Publish ROS occupancy grid"""
        
        grid_msg = OccupancyGrid()
        grid_msg.header = header
        grid_msg.header.frame_id = "base_link"  # Robot frame
        
        # Grid info
        grid_msg.info.resolution = self.bev_resolution
        grid_msg.info.width = self.bev_cells
        grid_msg.info.height = self.bev_cells
        
        # Origin (bottom-left corner of grid in world coordinates)
        grid_msg.info.origin.position.x = -self.bev_size / 2
        grid_msg.info.origin.position.y = -self.bev_size / 2
        grid_msg.info.origin.position.z = 0.0
        grid_msg.info.origin.orientation.w = 1.0
        
        # Convert our grid to ROS format
        # Our format: 0=free, track_id=occupied
        # ROS format: 0=free, 100=occupied, -1=unknown
        ros_grid = np.zeros_like(self.bev_grid, dtype=np.int8)
        ros_grid[self.bev_grid > 0] = 100  # Any track_id becomes occupied
        
        # Flatten and flip Y axis for ROS convention
        grid_msg.data = np.flip(ros_grid, axis=0).flatten().tolist()
        
        self.bev_grid_pub.publish(grid_msg)

    def publish_visualization_markers(self, header):
        """Publish visualization markers for RViz"""
        
        marker_array = MarkerArray()
        
        for detection in self.current_detections.values():
            marker = Marker()
            marker.header = header
            marker.header.frame_id = "base_link"
            marker.ns = "person_circles"
            marker.id = detection.track_id
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            
            # Position
            x_robot, y_robot = detection.position_robot
            marker.pose.position.x = x_robot
            marker.pose.position.y = y_robot
            marker.pose.position.z = 0.85  # Human center height
            marker.pose.orientation.w = 1.0
            
            # Scale (cylinder)
            marker.scale.x = detection.circle_radius * 2  # diameter
            marker.scale.y = detection.circle_radius * 2  # diameter
            marker.scale.z = 1.7  # human height
            
            # Color based on confidence
            if detection.confidence_level == "LIDAR_VALIDATED":
                marker.color.r, marker.color.g, marker.color.b = 0.0, 1.0, 0.0  # Green
            elif detection.confidence_level == "LIDAR_ENHANCED":
                marker.color.r, marker.color.g, marker.color.b = 1.0, 1.0, 0.0  # Yellow
            else:
                marker.color.r, marker.color.g, marker.color.b = 1.0, 0.5, 0.0  # Orange
            marker.color.a = 0.6
            
            # Lifetime
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = int(0.5 * 1e9)  # 500ms
            
            marker_array.markers.append(marker)
        
        self.marker_pub.publish(marker_array)

    # ═══════════ UTILITY FUNCTIONS ═══════════
    
    def depth_to_numpy(self, depth_msg: Image) -> Optional[np.ndarray]:
        """Convert ROS depth image to numpy array"""
        try:
            if depth_msg.encoding == "16UC1":
                img = self.bridge.imgmsg_to_cv2(depth_msg).astype(np.float32)
                return img * 0.001  # mm to meters
            elif depth_msg.encoding == "32FC1":
                return self.bridge.imgmsg_to_cv2(depth_msg)
            else:
                self.get_logger().error(f"❌ Unsupported depth encoding: {depth_msg.encoding}")
                return None
        except Exception as e:
            self.get_logger().error(f"❌ CvBridge error: {e}")
            return None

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
