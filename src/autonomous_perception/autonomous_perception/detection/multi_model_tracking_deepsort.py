#!/usr/bin/env python3
# filepath: object_detection_pkg/multi_model_tracking_ros2.py

import os
import time
import cv2
import numpy as np
import torch
import onnxruntime as ort
from deep_sort_realtime.deepsort_tracker import DeepSort

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from std_msgs.msg import String
import sys
import os
from types import SimpleNamespace

# Fix ByteTracker import
import ament_index_python.packages
pkg_path = ament_index_python.packages.get_package_prefix('autonomous_perception') + '/../../src/autonomous_perception'
BYTETRACK_PATH = os.path.join(pkg_path, "autonomous_perception", "detection", "ByteTrack")
BYTETRACK_AVAILABLE = False

# Debug: Print current path
print(f"Current working directory: {os.getcwd()}")
#print(f"Python path: {sys.path[:3]}")  # First 3 paths

# Try multiple import methods
try:
    # Method 1: Add to path if not exists
    if BYTETRACK_PATH not in sys.path:
        sys.path.insert(0, BYTETRACK_PATH)
        print(f"Added {BYTETRACK_PATH} to sys.path")
    
    # Check if yolox module exists
    import importlib.util
    spec = importlib.util.find_spec("yolox")
    if spec is not None:
        print(f"Found yolox at: {spec.origin}")
    
    # Try import
    from yolox.tracker.byte_tracker import BYTETracker
    BYTETRACK_AVAILABLE = True
    print("✅ ByteTracker loaded successfully")
    
except ImportError as e:
    print(f"❌ ByteTracker import error: {e}")

# ─────────────────────────────────────────┐
#           1. Configuration                │
# ─────────────────────────────────────────┘
class Config:
    # Common thresholds
    conf_threshold = 0.25
    iou_threshold = 0.40
    
    # Model paths - UPDATE THESE TO YOUR PATHS
    yolo11_path = os.path.join(pkg_path, "models", "yolo11n.onnx")
    mobilenet_prototxt = os.path.join(pkg_path, "models", "deploy.prototxt")
    mobilenet_model = os.path.join(pkg_path, "models", "mobilenet_iter_73000.caffemodel")
    efficientdet_path = os.path.join(pkg_path, "models", "efficientdet-d0.pth")
    
    # DeepSort parameters (giống node cũ)
    deepsort_max_age = 60    # giữ track 
    deepsort_n_init = 5
    deepsort_nn_budget = 600
    deepsort_max_cosine_distance = 0.6
    deepsort_max_iou_distance = 0.7

    # ByteTracker parameters
    byte_track_thresh = 0.15 
    byte_track_buffer = 100  # Very long memory
    byte_match_thresh = 0.8  # Strict matching
    byte_min_box_area = 50
    byte_mot20 = False
    byte_frame_rate = 30

# COCO classes
COCO_CLASSES = [
    'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
    'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat',
    'dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack',
    'umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
    'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
    'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
    'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair',
    'couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
    'remote','keyboard','cell phone','microwave','oven','toaster','sink',
    'refrigerator','book','clock','vase','scissors','teddy bear','hair drier',
    'toothbrush'
]

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
               "sofa", "train", "tvmonitor"]

PERSON_CLASS_ID = COCO_CLASSES.index('person')

# Colors for tracking (giống node cũ)
np.random.seed(42)
TRACK_COLORS = np.random.randint(0, 255, size=(100, 3))

# ─────────────────────────────────────────┐
#           2. Model Handlers               │
# ─────────────────────────────────────────┘

class UnifiedTrack:
    """Unified track format for all trackers"""
    def __init__(self, track_id, bbox, confidence=1.0, is_confirmed=True):
        self.track_id = track_id
        self._bbox = bbox  # [x1, y1, x2, y2]
        self.det_conf = confidence
        self._is_confirmed = is_confirmed
        
    def is_confirmed(self):
        return self._is_confirmed
    
    def to_tlbr(self):
        return self._bbox
    
    @property
    def tlbr(self):
        return self._bbox

# ─────────────────────────────────────────┐
#        Improved Tracker Classes           │
# ─────────────────────────────────────────┘

class BaseTracker:
    """Base class for all trackers"""
    def __init__(self):
        self.name = "Base"
        
    def update(self, detections, frame):
        """Update tracker with detections
        Returns: list of UnifiedTrack objects
        """
        raise NotImplementedError
        
    def reset(self):
        """Reset tracker"""
        raise NotImplementedError

class DeepSortTracker(BaseTracker):
    def __init__(self):
        super().__init__()
        self.name = "DeepSort"
        self.tracker = DeepSort(
            max_age=Config.deepsort_max_age,
            n_init=Config.deepsort_n_init,
            nn_budget=Config.deepsort_nn_budget,
            max_cosine_distance=Config.deepsort_max_cosine_distance,
            max_iou_distance=Config.deepsort_max_iou_distance,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True,
            embedder_model_name="osnet_x0_25",
            polygon=False,
            today=None,
        )
        
    def update(self, detections, frame):
        """Update DeepSort tracker - returns UnifiedTrack objects"""
        # Update native tracker
        native_tracks = self.tracker.update_tracks(detections, frame=frame)
        
        # Convert to unified format
        unified_tracks = []
        for track in native_tracks:
            try:
                # Get track info safely
                track_id = track.track_id
                is_confirmed = track.is_confirmed() if hasattr(track, 'is_confirmed') else True
                
                # Get bbox
                if hasattr(track, 'to_tlbr'):
                    bbox = track.to_tlbr()
                elif hasattr(track, 'tlbr'):
                    bbox = track.tlbr
                else:
                    continue  # Skip if no bbox
                
                # Get confidence
                confidence = getattr(track, 'det_conf', 1.0)
                
                # Create unified track
                unified = UnifiedTrack(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=confidence,
                    is_confirmed=is_confirmed
                )
                unified_tracks.append(unified)
                
            except Exception as e:
                self.get_logger().debug(f"Error converting DeepSort track: {e}")
                continue
                
        return unified_tracks
    
    def reset(self):
        # Reset DeepSort
        self.tracker = DeepSort(
            max_age=Config.deepsort_max_age,
            n_init=Config.deepsort_n_init,
            nn_budget=Config.deepsort_nn_budget,
            max_cosine_distance=Config.deepsort_max_cosine_distance,
            max_iou_distance=Config.deepsort_max_iou_distance,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True,
            embedder_model_name="osnet_x1_0",
            polygon=False,
            today=None,
        )

class ByteTrackerWrapper(BaseTracker):
    def __init__(self):
        super().__init__()
        self.name = "ByteTracker"
        
        
        self.tracker_args = SimpleNamespace(
            track_thresh=Config.byte_track_thresh,
            track_buffer=Config.byte_track_buffer,
            match_thresh=Config.byte_match_thresh,
            min_box_area=Config.byte_min_box_area,
            mot20=Config.byte_mot20
        )
        self.tracker = BYTETracker(self.tracker_args, frame_rate=Config.byte_frame_rate)
        
    def update(self, detections, frame):
        """Update ByteTracker - returns UnifiedTrack objects"""
        # Convert detections to ByteTracker format
        if len(detections) == 0:
            byte_dets = np.empty((0, 5))
        else:
            byte_dets = []
            for det in detections:
                bbox, conf, cls_id = det
                x, y, w, h = bbox
                # ByteTracker expects [x1, y1, x2, y2, score]
                byte_dets.append([x, y, x+w, y+h, conf])
            byte_dets = np.array(byte_dets)
        
        # Update native tracker
        online_targets = self.tracker.update(byte_dets, 
                                            [frame.shape[0], frame.shape[1]], 
                                            [frame.shape[0], frame.shape[1]])
        
        # Convert to unified format
        unified_tracks = []
        for t in online_targets:
            try:
                # ByteTracker tracks are always "confirmed" (online)
                unified = UnifiedTrack(
                    track_id=t.track_id,
                    bbox=t.tlbr,  # Already [x1, y1, x2, y2]
                    confidence=t.score if hasattr(t, 'score') else 1.0,
                    is_confirmed=True
                )
                unified_tracks.append(unified)
                
            except Exception as e:
                self.get_logger().debug(f"Error converting ByteTracker track: {e}")
                continue
                
        return unified_tracks
    
    def reset(self):
        self.tracker = BYTETracker(self.tracker_args, frame_rate=Config.byte_frame_rate)




class BaseDetector:
    """Base class for all detectors"""
    def __init__(self):
        self.name = "Base"
        
    def detect(self, frame):
        """Returns list of detections: [{'bbox': [x1,y1,x2,y2], 'confidence': float, 'class_id': int}]"""
        raise NotImplementedError
    

class YOLODetector(BaseDetector):
    def __init__(self, model_path):
        super().__init__()
        self.name = "YOLO11"
        providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        
    def detect(self, frame):
        target_size = (self.input_shape[3], self.input_shape[2])
        
        # Preprocess
        resized = cv2.resize(frame, target_size)
        normalized = resized.astype(np.float32) / 255.0
        tensor = np.transpose(normalized, (2, 0, 1))
        tensor = np.expand_dims(tensor, 0)
        
        # Inference
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        
        # Postprocess (VECTORIZED FOR SPEED)
        preds = outputs[0][0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
            
        scale_x = frame.shape[1] / target_size[0]
        scale_y = frame.shape[0] / target_size[1]
        
        detections = []
        if preds.shape[0] > 0:
            boxes = preds[:, :4]
            scores = preds[:, 4:4+len(COCO_CLASSES)]
            
            class_ids = np.argmax(scores, axis=1)
            confidences = np.max(scores, axis=1)
            
            mask = (class_ids == PERSON_CLASS_ID) & (confidences >= Config.conf_threshold)
            
            filtered_boxes = boxes[mask]
            filtered_confidences = confidences[mask]
            filtered_class_ids = class_ids[mask]
            
            for i in range(len(filtered_boxes)):
                x_c, y_c, w, h = filtered_boxes[i]
                
                x1 = int(max(0, (x_c - w/2) * scale_x))
                y1 = int(max(0, (y_c - h/2) * scale_y))
                x2 = int(min(frame.shape[1]-1, (x_c + w/2) * scale_x))
                y2 = int(min(frame.shape[0]-1, (y_c + h/2) * scale_y))
                
                if x2 <= x1 or y2 <= y1:
                    continue
                if (x2-x1) < 30 or (y2-y1) < 30:
                    continue
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(filtered_confidences[i]),
                    'class_id': int(filtered_class_ids[i])
                })
                
        return self.apply_nms(detections)
    
    def apply_nms(self, detections):
        if not detections:
            return []
            
        boxes = [d['bbox'] for d in detections]
        scores = [d['confidence'] for d in detections]
        
        boxes_for_nms = [[x1, y1, x2-x1, y2-y1] for x1,y1,x2,y2 in boxes]
        indices = cv2.dnn.NMSBoxes(boxes_for_nms, scores, Config.conf_threshold, Config.iou_threshold)
        
        if len(indices) > 0:
            if isinstance(indices[0], (list, np.ndarray)):
                return [detections[i[0]] for i in indices]
            else:
                return [detections[i] for i in indices]
        return []

class MobileNetDetector(BaseDetector):
    def __init__(self, prototxt_path, model_path):
        super().__init__()
        self.name = "MobileNet-SSD"
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
        
    def detect(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 
                                     0.007843, (300, 300), 127.5)
        
        self.net.setInput(blob)
        outputs = self.net.forward()
        
        detections = []
        person_class_id = VOC_CLASSES.index('person')
        
        for detection in outputs[0, 0, :, :]:
            confidence = float(detection[2])
            class_id = int(detection[1])
            
            if confidence > Config.conf_threshold and class_id == person_class_id:
                x1 = int(detection[3] * w)
                y1 = int(detection[4] * h)
                x2 = int(detection[5] * w)
                y2 = int(detection[6] * h)
                
                # Filter small boxes
                if x2 > x1 + 30 and y2 > y1 + 30:
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': confidence,
                        'class_id': 0  # person
                    })
                    
        return detections

class EfficientDetDetector(BaseDetector):
    def __init__(self, model_path):
        super().__init__()
        self.name = "EfficientDet"
        
        # Import EfficientDet modules
        import sys
        sys.path.append(os.path.join(pkg_path, "autonomous_perception", "detection", "Yet-Another-EfficientDet-Pytorch"))
        
        try:
            from backbone import EfficientDetBackbone
            from efficientdet.utils import BBoxTransform, ClipBoxes
            from utils.utils import postprocess
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = EfficientDetBackbone(compound_coef=0, num_classes=90)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            
            self.regressBoxes = BBoxTransform()
            self.clipBoxes = ClipBoxes()
            self.postprocess = postprocess
            
        except Exception as e:
            print(f"Error loading EfficientDet: {e}")
            raise
            
    def detect(self, frame):
        target_size = (512, 512)
        detections = []

        # ===== Preprocess =====
        resized = cv2.resize(frame, target_size)
        normalized = resized.astype(np.float32) / 255.0
        tensor = np.transpose(normalized, (2, 0, 1))  # HWC -> CHW
        tensor = np.expand_dims(tensor, 0)  # Add batch dim
        tensor = torch.from_numpy(tensor).float().to(self.device)

        # ===== Inference =====
        with torch.no_grad():
            features, regression, classification, anchors = self.model(tensor)
            outputs = self.postprocess(
                tensor, anchors, regression, classification,
                self.regressBoxes, self.clipBoxes,
                threshold=Config.conf_threshold,
                iou_threshold=Config.iou_threshold
            )

        # ===== Parse outputs =====
        if len(outputs) > 0:
            result = outputs[0]  # dict with keys: 'rois', 'class_ids', 'scores'
            rois = result.get('rois', np.array([]))
            class_ids = result.get('class_ids', np.array([]))
            scores = result.get('scores', np.array([]))
        else:
            rois = np.array([])
            class_ids = np.array([])
            scores = np.array([])

        if rois is None or len(rois) == 0:
            return []

        # ===== Scale back boxes to original image size =====
        scale_x = frame.shape[1] / target_size[0]
        scale_y = frame.shape[0] / target_size[1]

        for i in range(len(rois)):
            x1, y1, x2, y2 = rois[i]
            cls_id = int(class_ids[i])
            score = float(scores[i])

            # Only keep person detections with high confidence
            if cls_id != PERSON_CLASS_ID or score < Config.conf_threshold:
                continue

            # Scale coordinates
            x1 = int(max(0, x1 * scale_x))
            y1 = int(max(0, y1 * scale_y))
            x2 = int(min(frame.shape[1] - 1, x2 * scale_x))
            y2 = int(min(frame.shape[0] - 1, y2 * scale_y))

            # Filter invalid or small boxes
            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) < 30 or (y2 - y1) < 30:
                continue

            detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': score,
                'class_id': cls_id
            })

        # Apply NMS if needed
        return self.apply_nms(detections)

    
    def apply_nms(self, detections):
        if not detections:
            return []
            
        boxes = [d['bbox'] for d in detections]
        scores = [d['confidence'] for d in detections]
        
        boxes_for_nms = [[x1, y1, x2-x1, y2-y1] for x1,y1,x2,y2 in boxes]
        indices = cv2.dnn.NMSBoxes(boxes_for_nms, scores, Config.conf_threshold, Config.iou_threshold)
        
        if len(indices) > 0:
            if isinstance(indices[0], (list, np.ndarray)):
                return [detections[i[0]] for i in indices]
            else:
                return [detections[i] for i in indices]
        return []

# ─────────────────────────────────────────┐
#      3. Helper Functions (từ node cũ)     │
# ─────────────────────────────────────────┘

def filter_overlapping_detections(detections, overlap_threshold=0.3):
    """Lọc detection chồng lấp (từ node cũ)"""
    if len(detections) <= 1:
        return detections
    
    sorted_dets = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    filtered = []
    
    for det in sorted_dets:
        x1, y1, x2, y2 = det['bbox']
        det_area = (x2 - x1) * (y2 - y1)
        
        keep = True
        for kept_det in filtered:
            kx1, ky1, kx2, ky2 = kept_det['bbox']
            
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            
            if ix2 > ix1 and iy2 > iy1:
                intersect = (ix2 - ix1) * (iy2 - iy1)
                kept_area = (kx2 - kx1) * (ky2 - ky1)
                union = det_area + kept_area - intersect
                iou = intersect / union
                
                if iou > overlap_threshold:
                    keep = False
                    break
        
        if keep:
            filtered.append(det)
    
    return filtered

def draw_track(frame, track):
    """Vẽ track (từ node cũ)"""
    if not track.is_confirmed():
        return False

    try:
        tid = int(track.track_id)
    except Exception:
        tid = abs(hash(track.track_id)) % 10_000

    x1, y1, x2, y2 = map(int, track.to_tlbr())
    if x2 <= x1 or y2 <= y1:
        return False

    color = tuple(int(c) for c in TRACK_COLORS[tid % len(TRACK_COLORS)])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    label = f"Person #{tid}"
    (w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
    cv2.putText(frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return True

# ─────────────────────────────────────────┐
#    4. ROS2 Node (giống output node cũ)    │
# ─────────────────────────────────────────┘

class MultiModelTrackingNode(Node):
    def __init__(self):
        super().__init__('object_tracking_node')
        
        # Declare parameters
        self.declare_parameter('model_type', 'yolo')  # 'yolo', 'mobilenet', 'efficientdet'
        self.declare_parameter('tracker_type', 'bytetrack')  # 'deepsort', 'bytetrack'
        
        # Get parameters
        model_type = self.get_parameter('model_type').value
        tracker_type = self.get_parameter('tracker_type').value
        
        # Initialize detector
        self.detector = self.init_detector(model_type)
        self.get_logger().info(f"Using {self.detector.name} detector")
        
        # Initialize tracker
        self.tracker = self.init_tracker(tracker_type)
        self.get_logger().info(f"Using {self.tracker.name} tracker")
        
        # ROS2 setup (GIỐNG NODE CŨ)
        self.bridge = CvBridge()
        
        # Subscribers
        self.sub = self.create_subscription(
            Image, '/camera/rgb/image_raw', self.image_cb, 10)
        
        # Publishers (GIỐNG NODE CŨ)
        self.pub = self.create_publisher(
            Image, '/object_tracking/processed_image', 10)
        
        self.det_pub = self.create_publisher(
            Detection2DArray, '/object_tracking/detections', 10)
        
        # Optional: topics để switch model/tracker runtime
        self.model_switch_sub = self.create_subscription(
            String, '/object_tracking/switch_model', self.switch_model_callback, 10)
        
        self.tracker_switch_sub = self.create_subscription(
            String, '/object_tracking/switch_tracker', self.switch_tracker_callback, 10)
        
        # FPS counter
        self.start_t = time.time()
        self.frame_cnt = 0
        
        self.get_logger().info(f"Object-Tracking node started: {self.detector.name} + {self.tracker.name} ✅")
        
    def init_detector(self, model_type):
        """Initialize detector based on type"""
        try:
            if model_type == 'yolo':
                return YOLODetector(Config.yolo11_path)
            elif model_type == 'mobilenet':
                return MobileNetDetector(Config.mobilenet_prototxt, Config.mobilenet_model)
            elif model_type == 'efficientdet':
                return EfficientDetDetector(Config.efficientdet_path)
            else:
                self.get_logger().warn(f"Unknown model type: {model_type}, using YOLO")
                return YOLODetector(Config.yolo11_path)
        except Exception as e:
            self.get_logger().error(f"Failed to init {model_type}: {e}")
            self.get_logger().info("Falling back to YOLO")
            return YOLODetector(Config.yolo11_path)
    
    def init_tracker(self, tracker_type):
        """Initialize tracker based on type"""
        try:
            if tracker_type == 'deepsort':
                return DeepSortTracker()
            elif tracker_type == 'bytetrack':
                if not BYTETRACK_AVAILABLE:
                    self.get_logger().warn("ByteTracker not available, using DeepSort")
                    return DeepSortTracker()
                return ByteTrackerWrapper()
            else:
                self.get_logger().warn(f"Unknown tracker type: {tracker_type}, using DeepSort")
                return DeepSortTracker()
        except Exception as e:
            self.get_logger().error(f"Failed to init {tracker_type}: {e}")
            self.get_logger().info("Falling back to DeepSort")
            return DeepSortTracker()
            
    def switch_model_callback(self, msg):
        """Switch detector at runtime"""
        model_type = msg.data
        self.get_logger().info(f"Switching to {model_type} detector...")
        
        try:
            self.detector = self.init_detector(model_type)
            self.tracker.reset()  # Reset tracker when switching model
            self.get_logger().info(f"Switched to {self.detector.name}")
        except Exception as e:
            self.get_logger().error(f"Failed to switch model: {e}")
    
    def switch_tracker_callback(self, msg):
        """Switch tracker at runtime"""
        tracker_type = msg.data
        self.get_logger().info(f"Switching to {tracker_type} tracker...")
        
        try:
            self.tracker = self.init_tracker(tracker_type)
            self.get_logger().info(f"Switched to {self.tracker.name}")
        except Exception as e:
            self.get_logger().error(f"Failed to switch tracker: {e}")
            
    def image_cb(self, msg: Image):
        """Callback với unified track handling"""
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.frame_cnt += 1

        # --- Detection ---
        detections = self.detector.detect(frame)
        detections = filter_overlapping_detections(detections, overlap_threshold=0.7)

        # --- Format for tracker ---
        formatted_dets = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            w, h = x2-x1, y2-y1
            bbox = [x1, y1, w, h]
            conf = det['confidence']
            formatted_dets.append((bbox, conf, int(PERSON_CLASS_ID)))

        # --- Update tracker (returns UnifiedTrack objects) ---
        tracks = self.tracker.update(formatted_dets, frame)

        # --- Build Detection2DArray ---
        det_arr = Detection2DArray()
        det_arr.header.stamp = msg.header.stamp
        det_arr.header.frame_id = msg.header.frame_id

        drawn_count = 0
        for track in tracks:
            # Unified interface - works for both trackers
            if not track.is_confirmed():
                continue

            try:
                bbox = track.to_tlbr()
                x1, y1, x2, y2 = map(int, bbox)
                
                # Validate bbox
                if x2 <= x1 or y2 <= y1:
                    continue
                    
                x_c = (x1 + x2) / 2.0
                y_c = (y1 + y2) / 2.0
                w = x2 - x1
                h = y2 - y1

                # Build detection message
                det = Detection2D()
                det.id = str(track.track_id)
                det.bbox.size_x = float(w)
                det.bbox.size_y = float(h)

                # Handle center
                center = det.bbox.center
                if hasattr(center, "x"):
                    center.x = float(x_c)
                    center.y = float(y_c)
                    if hasattr(center, "theta"):
                        center.theta = 0.0
                elif hasattr(center, "position"):
                    center.position.x = float(x_c)
                    center.position.y = float(y_c)
                    if hasattr(center, "orientation") and hasattr(center.orientation, "w"):
                        center.orientation.w = 1.0

                # Hypothesis
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = "person"
                hyp.hypothesis.score = float(track.det_conf)
                det.results.append(hyp)

                det_arr.detections.append(det)
                
                # Draw track
                if draw_track(frame, track):
                    drawn_count += 1
                    
            except Exception as e:
                self.get_logger().debug(f"Error processing track: {e}")
                continue

        # Publish detections
        self.det_pub.publish(det_arr)

        # Overlay info with EMA FPS (hiển thị tốc độ hiện tại, không phải trung bình từ đầu)
        current_time = time.time()
        if not hasattr(self, 'last_frame_time'):
            self.last_frame_time = current_time
            self.ema_fps = 0.0
        else:
            dt = current_time - self.last_frame_time
            if dt > 0:
                current_fps = 1.0 / dt
                if self.ema_fps == 0.0:
                    self.ema_fps = current_fps
                else:
                    self.ema_fps = 0.9 * self.ema_fps + 0.1 * current_fps
            self.last_frame_time = current_time
            
        info_text = f"{self.detector.name}+{self.tracker.name} | Frame:{self.frame_cnt} | FPS:{self.ema_fps:.1f} | Tracks:{drawn_count}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Publish processed image
        self.pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))
        
        # Log periodically
        if self.frame_cnt % 50 == 0:
            self.get_logger().info(f"Processed frame {self.frame_cnt}: {drawn_count} tracks published")


def main(args=None):
    rclpy.init(args=args)
    node = MultiModelTrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()