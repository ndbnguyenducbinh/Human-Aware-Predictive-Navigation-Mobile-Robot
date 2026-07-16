# Autonomous Perception: 3D Multi-Object Detection and BEV Tracking

![System Architecture](../architecture.jpeg)

> [!NOTE]
> Đây là **phần khởi đầu (initial release)** của dự án, tập trung vào mô hình phát hiện vật thể 3D đa đối tượng và thuật toán tracking trên mặt phẳng hình chiếu mắt chim (Birds-Eye-View - BEV). Các thành phần khác như **Evaluation (đánh giá)** và **Deployment (triển khai thực tế)** sẽ được tải lên sau.

---

## 1. Môi trường & Phiên bản (Environment & Versions)
* **Hệ điều hành:** Ubuntu 22.04 LTS (Jammy Jellyfish)
* **ROS 2:** Humble Hawksbill
* **Trình mô phỏng:** Ignition Gazebo (Fortress)
* **Ngôn ngữ:** Python 3.10
* **Deep Learning Runtime:** ONNX Runtime (Hỗ trợ TensorRT / CUDA Execution Providers cho tăng tốc phần cứng GPU, tự động fallback về CPU nếu thiếu thư viện bổ trợ)

---

## 2. Cấu trúc thư mục (Repository Structure)
Repository này đã được cấu hình loại bỏ các package phụ bằng `.gitignore` và chỉ tập trung giữ lại package cốt lõi:

* **`autonomous_perception/`** (Package ROS 2 chính)
  * **`autonomous_perception/bev/BEVv5.py`:** Chứa thuật toán chiếu góc nhìn BEV, phân cụm GMM (Gaussian Mixture Model) để tách/chia cụm chiều sâu khi người chồng lấn, bộ lọc Kalman Filter tối ưu hóa tốc độ di chuyển và bộ quản lý trạng thái Tracker (`ACTIVE`, `OCCLUDED`, `LOST`).
  * **`autonomous_perception/detection/multi_model_tracking_deepsort.py`:** Chứa pipeline phát hiện đối tượng dựa trên YOLOv8 (ONNX) tối ưu hóa vector hóa xử lý bounding box.
  * **`launch/`:** Các file launch khởi chạy hệ thống mô phỏng và các node nhận thức:
    * `main.launch.py`: Khởi động Rviz2, Gazebo Warehouse, YOLO Detection, và BEV Tracking.
    * `sim_bringup.launch.py`: Cấu hình spawn robot (`my_robot`) và cầu nối ROS 2 - Ignition Bridge.
  * **`worlds/warehouse.sdf`:** File mô tả môi trường kho hàng (Warehouse) trong Gazebo, bao gồm robot và actor di chuyển.

---

## 3. Phương pháp (Methodology)

### A. Nhận dạng đối tượng & Chiếu BEV 3D
* Hệ thống sử dụng mô hình **YOLOv8** dạng ONNX để phát hiện 2D bounding box của người đi bộ từ dữ liệu camera RGB.
* Giá trị chiều sâu tương ứng được lấy từ **Depth Map** của camera RGB-D và căn chỉnh với bounding box 2D.
* Tọa độ pixel (u, v) cùng giá trị độ sâu tương ứng được chiếu ngược về không gian camera 3D, sau đó chuyển sang hệ tọa độ của robot/thế giới để tạo bản đồ phân bố điểm BEV.

### B. Phân tách chồng lấn bằng GMM (Gaussian Mixture Model)
* Khi các đối tượng đi gần hoặc chồng lấn nhau trên ảnh 2D, đám mây điểm BEV tương ứng sẽ được phân tích bằng mô hình phân phối hỗn hợp Gauss (GMM) để ước lượng chính xác tâm của từng đối tượng độc lập, hạn chế tối đa việc gộp cụm hoặc mất dấu.

### C. Tracker & Bộ lọc Kalman Filter cải tiến
* Sử dụng mô hình vận tốc không đổi (Constant Velocity Model) với thời gian thực tính theo wall-clock (`time.monotonic()`) để tránh trễ thời gian mô phỏng lúc khởi động.
* **Xử lý che khuất (Occlusion Handling):** Khi đối tượng rơi vào trạng thái bị che khuất (`OCCLUDED` được phân tích bởi GMM), hệ thống tự động nhân ma trận nhiễu đo (Measurement Noise Covariance) lên 20 lần để thuật toán tin cậy hơn vào quỹ đạo dự đoán của Kalman Filter.
* **Kế thừa trạng thái (State Inheritance):** Khi đối tượng xuất hiện trở lại, Tracker kế thừa lại toàn bộ thông tin vận tốc cũ từ sub-track che khuất, ngăn ngừa tình trạng reset vận tốc về 0.
* **Lọc nhiễu chuyển động:** Giới hạn bước nhảy vị trí đột ngột tối đa giữa 2 khung hình (`MAX_POS_JUMP = 0.4m`) và giới hạn tốc độ đi bộ tối đa (`MAX_WALKING_SPEED = 2.0 m/s`).

---

## 4. Hướng dẫn chạy Demo

1. **Build package nhận thức:**
   ```bash
   colcon build --symlink-install --packages-select autonomous_perception
   ```
2. **Source workspace:**
   ```bash
   source install/setup.bash
   ```
3. **Launch mô phỏng và nhận thức:**
   ```bash
   ros2 launch autonomous_perception main.launch.py world:=warehouse
   ```

---

## 5. Hướng dẫn thêm Human / Actor di chuyển trong Simulation

Trong Gazebo Ignition, người di chuyển được định nghĩa qua thẻ `<actor>`. Hiện tại file `warehouse.sdf` chỉ giữ lại **1 human duy nhất** để chạy thử nghiệm demo đơn giản.

### A. Cấu trúc XML của một Actor trong SDF
Để thêm một actor mới, mở file `src/autonomous_perception/worlds/warehouse.sdf` và chèn đoạn code sau vào trước thẻ kết thúc `</world>`:

```xml
<actor name="male_walking_demo">
  <!-- Điểm spawn ban đầu (X Y Z Roll Pitch Yaw) -->
  <pose>6 -5 -1.05 0 0 0</pose>
  
  <!-- Mesh và Scale hình dáng -->
  <skin>
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
  </skin>
  
  <!-- Animation đi bộ -->
  <animation name="walking">
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
    <interpolate_x>true</interpolate_x>
  </animation>

  <!-- Quỹ đạo di chuyển tuần hoàn -->
  <script>
    <loop>true</loop>
    <auto_start>true</auto_start>
    <trajectory id="0" type="walking">
      <!-- Tại thời điểm t=0s, ở vị trí x=6, y=-5, hướng nhìn yaw=0 -->
      <waypoint>
        <time>0</time>
        <pose>6 -5 -1.05 0 0 0</pose>
      </waypoint>
      
      <!-- Tại thời điểm t=12s, đi tới x=14, y=-5 -->
      <waypoint>
        <time>12</time>
        <pose>14 -5 -1.05 0 0 0</pose>
      </waypoint>
      
      <!-- Từ t=12s đến t=14s, đứng yên quay đầu (yaw=3.1416) -->
      <waypoint>
        <time>14</time>
        <pose>14 -5 -1.05 0 0 3.1416</pose>
      </waypoint>
      
      <!-- Tại thời điểm t=26s, đi ngược về x=6, y=-5 -->
      <waypoint>
        <time>26</time>
        <pose>6 -5 -1.05 0 0 3.1416</pose>
      </waypoint>
      
      <!-- Đứng xoay lại hướng ban đầu tại t=28s để lặp lại chu kỳ mượt mà -->
      <waypoint>
        <time>28</time>
        <pose>6 -5 -1.05 0 0 0</pose>
      </waypoint>
    </trajectory>
  </script>
</actor>
```

### B. Lưu ý quan trọng khi cấu hình Actor
1. **Lệch trục Z của Mesh (Mesh Z-offset):**
   * Các model human khác nhau có điểm gốc (origin) của mesh khác nhau.
   * Model **`Mingfei`** (tải trực tiếp từ Fuel): Yêu cầu cao độ mặt đất là `z = 0.02` (scale `0.0125`).
   * Model **`Walking_person`** (đường dẫn cục bộ `/test8/`): Yêu cầu cao độ mặt đất là `z = -1.05` (scale `0.5`). Cần thiết lập đúng để tránh nhân vật bị bay lơ lửng hoặc chìm dưới mặt sàn.
2. **Cấu hình làn di chuyển (Lane Separation):**
   * Robot camera đặt tại `x = 10, y = -10` nhìn thẳng hướng `+Y`.
   * Để actor luôn xuất hiện trong tầm nhìn và không bị va chạm vật lý gây kẹt đứng yên, hãy thiết lập các làn di chuyển song song dọc theo trục X (`x = 6` đến `x = 14`) với các tọa độ Y khác nhau (ví dụ: `y = -6`, `y = -5`, `y = -4`, `y = -3`).
3. **Mượt mà hóa chu kỳ:**
   * Hãy thiết lập waypoint cuối cùng trùng với waypoint đầu tiên cả về tọa độ và hướng quay (yaw) để actor khi kết thúc vòng lặp sẽ chuyển tiếp mượt mà, tránh hiện tượng giật giật (snapping) khung hình.