import asyncio
import base64
import json
from io import BytesIO
import cv2
import numpy as np
import websockets
from PIL import Image
import time
from queue import Queue


import matplotlib.pyplot as plt

from traffic_sign_detection import *
from lane_detection import *



# Initialize traffic sign classifier
traffic_sign_model = cv2.dnn.readNetFromONNX(
    r"traffic_sign_classifier_lenet_v3.onnx")

# Initialize image queue
image_queue = Queue(maxsize=3)

'''
# Hàm cập nhật biển báo global
def update_global_signs(signs):
    # Chỉ update những biển báo mới được phát hiện
    for i in range(len(current_sign)):
        # Chỉ khi nào phát hiện biển báo mới (signs[i] == True) 
        # thì mới update current_sign thành True
        if signs[i]:
            current_sign[i] = True
    return current_sign
'''
# Hàm cập nhật biển báo global
def update_global_signs(signs, last_detected_time, DETECTION_TIMEOUT=5):
    current_time = time.time()  # Lấy thời gian hiện tại
    #last_detected_time = [0] * len(current_sign)  # Khởi tạo mảng thời gian phát hiện cuối cùng
    
    for i in range(len(current_sign)):
        if signs[i]:  # Nếu phát hiện biển báo mới
            current_sign[i] = True
            last_detected_time[i] = current_time  # Cập nhật thời gian phát hiện
        elif (current_time - last_detected_time[i]) > DETECTION_TIMEOUT:
            # Nếu không phát hiện trong 5 giây, đặt lại biển báo về False
            current_sign[i] = False
            
    return current_sign

# Function to detect traffic signs and return relevant signals
def check_traffic_sign(image):
    draw = image.copy()  # Create a copy of the image for drawing
    detected_signs = detect_traffic_signs(image, traffic_sign_model, draw=draw)

    # Khởi tạo tất cả tín hiệu là False
    SIGN_right = SIGN_no_right = SIGN_straight = SIGN_left = SIGN_no_left = False

    # Kiểm tra từng loại biển báo
    for sign in detected_signs:
        if sign[0] == "right":
            SIGN_right = True
        elif sign[0] == "no_right":
            SIGN_no_right = True
        elif sign[0] == "straight":
            SIGN_straight = True
        elif sign[0] == "left":
            SIGN_left = True
        elif sign[0] == "no_left":
            SIGN_no_left = True

        # Vẽ bounding box trên hình ảnh
        x, y, w, h = sign[1], sign[2], sign[3], sign[4]  # Lấy tọa độ bounding box
        cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Vẽ hình chữ nhật màu xanh
        
        # Thêm tên biển báo vào hình ảnh
        cv2.putText(draw, sign[0], (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    current_sign_traffic = [SIGN_right, SIGN_no_right, SIGN_straight, SIGN_left, SIGN_no_left]

    # Hiển thị hình ảnh với các bounding box
    #cv2.imshow("Detected Traffic Signs", draw)
    #cv2.waitKey(1)

    # Trả về kết quả các tín hiệu
    return current_sign_traffic, draw

# Function to process signals and determine turning logic
def check_turning(current_sign, is_road_ahead):
    #return 0 là thẳng, 1 là phải, -1 là trái
    detect_sign_array = np.array(current_sign, dtype=int)#Chuyển thành ma trận
    A = np.array([[0, 1, 0],
                [1, 0, 1],
                [1, 0, 0],
                [0, 0, 1],
                [1, 1, 0]])
    C = np.dot(detect_sign_array, A)#Nhân 2 ma trận
    max_value = np.max(C) #Hệ số lớn nhất trong ma trận
    max_value_index = np.argmax(C) #Vị trí hệ số lớn nhất trong ma trận
    if (max_value!=0):
        if (C[0]==max_value and C[1]==max_value and C[2]!=max_value):#Vừa phải và thẳng
            if is_road_ahead:
                turing_output = 0
            else:
                turing_output = 1
        elif (C[0]==max_value and C[1]!=max_value and C[2]==max_value):#Vừa trái và thẳng
            if is_road_ahead:
                turing_output = 0
            else:
                turing_output = -1
        
        else:
            if (max_value_index==0):
                turing_output = 0
            elif (max_value_index==1):
                turing_output = 1
            elif (max_value_index==2):
                turing_output = -1
    else:
        turing_output = 0
    return turing_output
'''
class PIDController:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.prev_error = 0
        self.integral = 0
        self.prev_time = time.time()
        self.smoothing_window = [0] * 5  # To apply moving average

    def calculate(self, error):
        current_time = time.time()
        dt = current_time - self.prev_time if current_time - self.prev_time > 0 else 1

        # Proportional
        P = self.Kp * error

        # Integral
        self.integral += error * dt
        I = self.Ki * self.integral

        # Derivative
        D = self.Kd * (error - self.prev_error) / dt

        # PID Output
        output = P + I + D

        # Apply moving average for smoothing
        self.smoothing_window.append(output)
        self.smoothing_window.pop(0)
        smoothed_output = sum(self.smoothing_window) / len(self.smoothing_window)

        # Update state for next iteration
        self.prev_error = error
        self.prev_time = current_time

        return smoothed_output

# Adjusted PID gains
pid_controller = PIDController(Kp=0.01, Ki=0.0005, Kd=0.3)
'''

class PID(object):
    def __init__(self, kp=0.0, ki=0.0, kd=0.0, setpoint=0.0):
        # PID parameters
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint

        # Time tracking for integral and derivative terms
        self.time_extract = time.monotonic
        self._last_time = self.time_extract()

        # PID internal states
        self._last_state = None
        self._integral = 0

    def __call__(self, state):

        # Calculate error
        error = self.setpoint - state
        
        # Calculate derivative of the error
        d_state = state - self._last_state if self._last_state is not None else 0
        d_error = -d_state

        # Time elapsed since last call
        now = self.time_extract()
        d_time = now - self._last_time
        d_time = d_time if d_time != 0 else 1e-12  # Avoid division by zero

        # Proportional term
        P = self.kp * error
        print("P: ", P)

        # Integral term
        self._integral += error * d_time
        I = self.ki * self._integral
        print("I: ", I)

        # Derivative term
        D = self.kd * (d_error / d_time)
        print("D: ", D)

        # PID output (Control signal)
        output = P + I + D

        # Store current state and time for next iteration
        self._last_state = state
        self._last_time = now

        return output

# Instantiate the PID controller with initial values for kp, ki, kd
pid_controller = PID(kp=0.018, ki=0.005, kd=0.005, setpoint=0)  # Adjust values as necessary

# Global variables
turning_time_begin = 0
turning_locked = False  # New variable to lock turning for 1 second
current_sign = [False, False, False, False, False]
# Thứ tự: [right, no_right, straight, left, no_left]
last_detected_time = [0] * len(current_sign)  # Mảng thời gian phát hiện cuối cùng


async def process_image(websocket):
    global turning_time_begin, turning_locked, current_sign, last_detected_time , pid_controller

    while True:
        if not image_queue.empty():
            image = image_queue.get()
            current_time = time.time()

            # Lane detection
            bv_img , is_turning, is_turning_left, middle_pos, is_road_ahead, middle_pos_ahead = segmentation(image)
            cv2.imshow("Segmentation", bv_img)
            cv2.waitKey(1)

            # Traffic sign detection
            if not turning_locked:
                current_sign_traffic, draw = check_traffic_sign(image)
                current_sign = update_global_signs(current_sign_traffic, last_detected_time)
                print("current_sign: ", current_sign)

            turning_direction = check_turning(current_sign, is_road_ahead)
            print("Turning direction: ", turning_direction)

            # Turning logic
            if is_turning and not turning_locked:
                turning_time_begin = current_time
                turning_locked = True  # Lock turning to avoid updating signs
            else:
                if is_turning_left and not turning_locked:
                    if current_sign[3] and not current_sign[2]:
                        turning_direction = -1
                        turning_time_begin = current_time
                        turning_locked = True
                        #delay 0.01s
                        #await asyncio.sleep(0.05)
            
            if turning_locked:
                
                elapsed_time = current_time - turning_time_begin

                if turning_direction == 0:
                    # Go straight for 1 second
                    if elapsed_time < 0.3:
                        steering_angle = 0
                        throttle = 0.4
                    else:
                        # After 1 second, reset to normal lane following
                        turning_locked = False
                        is_turning = False
                        turning_time_begin = 0
                        current_sign = [False, False, False, False, False]  # Reset signs
                        steering_angle = 0
                        throttle = 0.4
                        print("Straight path complete, resetting signs and steering.")
                        #reset pid
                        #global pid_controller
                        pid_controller = PID(kp=0.017, ki=0.005, kd=0.001, setpoint=0)

                else:
                    # Turning logic for non-zero direction with angle adjustments between -1 and 1
                    if elapsed_time < 0.7:
                        # Increase angle from 0 to ±1 over 0.5 seconds
                        steering_angle = turning_direction * (elapsed_time / 0.7)
                        throttle = 0.3
                        print("Starting turn, increasing angle:", steering_angle)
                    elif elapsed_time < 1.5:
                        # Maintain max turning angle for 0.7 seconds
                        steering_angle = turning_direction  # ±1
                        throttle = 0.3
                        print("Maintaining turn with max angle:", steering_angle)
                    elif elapsed_time < 2:
                        # Reduce angle from ±1 back to 0 over 0.5 seconds
                        steering_angle = turning_direction * (1 - (elapsed_time - 1.5) / 0.5)
                        throttle = 0.3
                        print("Reducing turn angle:", steering_angle)
    
                    else:
                        # After  seconds, reset to normal lane following and enable sign updates
                        turning_locked = False
                        is_turning = False
                        turning_time_begin = 0
                        current_sign = [False, False, False, False, False]  # Reset signs
                        steering_angle = 0
                        throttle = 0.4
                        print("Turn complete, resetting signs and steering. Resuming sign updates.")
                        #reset pid
                        #global pid_controller
                        pid_controller = PID(kp=0.04, ki=0.005, kd=0.005, setpoint=0)

            else:
                # Normal lane following when not turning
                #print("middle_pos: ", middle_pos)
                center_diff = 160 - middle_pos
                print("center_diff: ", center_diff)
                if -5 < center_diff < 5:
                    steering_angle = 0
                else:
                    steering_angle = pid_controller(center_diff)
                    steering_angle = 0.7 * steering_angle

                    # nếu cua lệch lớn thì giảm tốc độ
                    if center_diff > 30 or center_diff < -30:
                        throttle = 0.1
                throttle = 0.3

            # Send the control signals to the simulation
            response = json.dumps({"throttle": throttle, "steering": steering_angle})
            await websocket.send(response)

            print(f"Throttle: {throttle}, Steering: {steering_angle}")
        
        await asyncio.sleep(0.01)  # Avoids busy waiting



# WebSocket handler to receive images and add them to the queue
async def receive_image(websocket, path):
    asyncio.create_task(process_image(websocket))  # Khởi động process_image với websocket
    while True:
        try:
            message = await websocket.recv()
            data = json.loads(message)
            image = Image.open(BytesIO(base64.b64decode(data["image"])))
            image = np.asarray(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if image_queue.full():
                image_queue.get()
            image_queue.put(image)
        except websockets.ConnectionClosed:
            break

# Main async function to start server
async def main():
    async with websockets.serve(receive_image, "0.0.0.0", 4567, ping_interval=None):
        await asyncio.Future()

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Shutting down...")