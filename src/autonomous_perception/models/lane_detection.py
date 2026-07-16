import json
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import time
from os import path
from enum import Enum
import time

# Load configuration from JSON
json_path = 'semantic_seg_ENet.conf.json'
with open(json_path, 'r') as config_file:
    config = json.load(config_file)

# Set parameters from config
model_file = 'Enet.onnx'
input_size = (config['model']['im_width'], config['model']['im_height'])
n_classes = config['model']['nclasses']
segmentation_thresh = config['segmentation_thresh']

# Parameters for turning



# TrafficObject class to define classes in segmentation
class TrafficObject(Enum):
    OTHER = 0
    ROAD = 1
    CAR = 2
    PEDESTRIAN = 3

    @classmethod
    def items(cls):
        return ['OTHER', 'ROAD', 'CAR', 'PEDESTRIAN']

# Colors for each class in segmentation
OBJECT_COLORS = {
    'OTHER': (0, 0, 0),          # Black
    'ROAD': (255, 0, 0),         # Blue
    'CAR': (0, 255, 0),          # Green
    'PEDESTRIAN': (0, 0, 255)    # Red
}

# Load ONNX model with ONNX Runtime
ort_session = ort.InferenceSession(model_file, providers=['CPUExecutionProvider'])

def mask_with_color(img, mask, color):
    color_mask = np.zeros(img.shape, img.dtype)
    color_mask[:,:] = color
    color_mask = cv2.bitwise_and(color_mask, color_mask, mask=mask)
    return cv2.addWeighted(color_mask, 0.5, img, 1, 0)

def get_visualization_img(img, road_mask):
    viz = img.copy()
    viz = mask_with_color(viz, road_mask, OBJECT_COLORS['ROAD'])
    return viz

def get_road_mask(preds):
    output_height, output_width = preds.shape[1], preds.shape[2]
    road_mask = np.zeros((output_height, output_width), np.uint8)
    
    road_index = TrafficObject.ROAD.value
    pred = preds[0, :, :, road_index].reshape((output_height, output_width))
    
    threshold = segmentation_thresh.get("ROAD", 0.5)
    road_mask[pred >= threshold] = 255
    
    return road_mask

def unwarp(img, src, dst):
    h, w = img.shape[:2]
    M = cv2.getPerspectiveTransform(src, dst)
    unwarped = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)
    return unwarped

def bird_view(source_img, isBridge=False):
    h, w = source_img.shape[:2]
    #src = np.float32([(100, 120), (220, 120), (0, 210), (320, 210)])
    #dst = np.float32([(120, 0), (w - 120, 0), (120, h), (w - 120, h)])
    src = np.float32([(100, 110), (230, 110), (0, 210), (320, 210)])
    dst = np.float32([(100, 0), (w - 100, 0), (100, h), (w - 100, h)])
    if isBridge:
        #src = np.float32([(50, 180), (270, 180), (0, 210), (320, 210)])
        #dst = np.float32([(80, 0), (w - 80, 0), (80, h), (w - 80, h)])
        src = np.float32([(50, 160), (270, 160), (0, 210), (320, 210)])
        dst = np.float32([(80, 0), (w - 80, 0), (80, h), (w - 80, h)])
    return unwarp(source_img, src, dst)

def segmentation(img):

    # khoi tao cac bien
    is_turning = False
    middle_pos = 160
    is_road_ahead = False
    middle_pos_ahead = 160
    is_turning_left = False


    # Resize frame to model input size
    resized_frame = cv2.resize(img, input_size)
    img = resized_frame.astype(np.float32)
    img[:,:,0] -= 103.939
    img[:,:,1] -= 116.779
    img[:,:,2] -= 123.68
    img = img[:, :, ::-1]

    # Prepare input for ONNX model
    net_input = np.expand_dims(img, axis=0)

    # Run ONNX model prediction
    ort_inputs = {ort_session.get_inputs()[0].name: net_input}
    preds = ort_session.run(None, ort_inputs)[0]

    # Get road mask from predictions
    road_mask = get_road_mask(preds)

    # Process contours to keep only the largest area in the road mask
    contours, _ = cv2.findContours(road_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    best = max(contours, key=cv2.contourArea) if contours else None
    if best is not None:
        road_mask[:, :] = 0
        cv2.drawContours(road_mask, [best], 0, 255, -1)

    # Visualize segmentation for ROAD class
    visualized_segmentation = get_visualization_img(resized_frame, road_mask)
    bv_img = bird_view(visualized_segmentation, isBridge=False)
    road_mask_bv = bird_view(road_mask, isBridge=False)

    # Turning logic
    
    intersection_area = road_mask_bv[140:230, :]
    lane_area = np.count_nonzero(intersection_area)

    print("Lane area: ", lane_area)

    area_to_turn = 11500
    area_to_turn_left = 8300
    if lane_area > area_to_turn:
        is_turning = True
        #print("Start turning")
    if lane_area > area_to_turn_left:
        is_turning_left = True
        #print("Start turning
        

    
    
    # Calculate steering angle if not turning
    interested_row = road_mask_bv[int(road_mask.shape[0] * 0.9), :].reshape(-1)
    ahead_row = road_mask_bv[int(road_mask.shape[0] * 0.1), :].reshape(-1)

    white_pixel = np.argwhere(interested_row > 0)
    if len(white_pixel) > 0:
        middle_pos = np.mean(white_pixel)
    else:
        middle_pos = road_mask.shape[1] // 2

    white_pixel_ahead = np.argwhere(ahead_row > 0)
    if len(white_pixel_ahead) > 0:
        middle_pos_ahead = np.mean(white_pixel_ahead)
        is_road_ahead = True
    
    

    return bv_img , is_turning, is_turning_left, middle_pos, is_road_ahead, middle_pos_ahead


'''
# Open video
video_path = 'output_video_hard.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Cannot open video.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame to model input size
    resized_frame = cv2.resize(frame, input_size)
    img = resized_frame.astype(np.float32)
    img[:,:,0] -= 103.939
    img[:,:,1] -= 116.779
    img[:,:,2] -= 123.68
    img = img[:, :, ::-1]

    # Prepare input for ONNX model
    net_input = np.expand_dims(img, axis=0)

    # Run ONNX model prediction
    ort_inputs = {ort_session.get_inputs()[0].name: net_input}
    preds = ort_session.run(None, ort_inputs)[0]

    # Get road mask from predictions
    road_mask = get_road_mask(preds)

    # Process contours to keep only the largest area in the road mask
    contours, _ = cv2.findContours(road_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    best = max(contours, key=cv2.contourArea) if contours else None
    if best is not None:
        road_mask[:, :] = 0
        cv2.drawContours(road_mask, [best], 0, 255, -1)

    # Visualize segmentation for ROAD class
    visualized_segmentation = get_visualization_img(resized_frame, road_mask)
    bv_img = bird_view(visualized_segmentation, isBridge=True)

    # Turning logic
    if is_turning:
        if turning_time_begin + 1 < time.time():
            is_turning = False
            print("Stop turning")
    else:
        intersection_area = road_mask[80:180, :]
        lane_area = np.count_nonzero(intersection_area)
        print("Lane area: ", lane_area)

        area_to_turn = 12000
        if lane_area > area_to_turn:
            print("Start turning")
            is_turning = True
            turning_time_begin = time.time()

    # Calculate steering angle if not turning
    interested_row = road_mask[int(road_mask.shape[0] * 0.7), :].reshape(-1)
    white_pixel = np.argwhere(interested_row > 0)
    middle_pos = np.mean(white_pixel) if len(white_pixel) > 0 else road_mask.shape[1] // 2
    print("Middle position: ", middle_pos)

    # Display segmented video
    cv2.imshow('Segmented Video', bv_img)
    cv2.imwrite('out_video.png', bv_img)
    
    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
'''