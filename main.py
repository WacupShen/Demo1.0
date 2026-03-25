import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QComboBox)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from collections import deque
import time


class WebcamController(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Webcam Control with YOLO")
        self.setGeometry(100, 100, 1400, 800)

        # 初始化摄像头
        self.cap = None
        self.is_capturing = False

        # 初始化YOLO模型
        self.model = YOLO('yolov8n-seg.pt')  # 使用分割模型
        self.target_class = "apple"  # 默认追踪苹果
        self.tracking_data = {
            'x': deque(maxlen=100),
            'y': deque(maxlen=100),
            'width': deque(maxlen=100),
            'height': deque(maxlen=100),
            'time': deque(maxlen=100)
        }
        self.start_time = None

        # 设置UI
        self.setup_ui()

        # 设置定时器
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # 设置实时绘图
        self.setup_plot()

    def setup_ui(self):
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)

        # 左侧：视频显示和控制
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_widget.setLayout(left_layout)

        # 视频显示标签
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("border: 1px solid black")
        self.video_label.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.video_label)

        # 控制按钮
        button_layout = QHBoxLayout()

        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.start_camera)
        button_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.clicked.connect(self.stop_camera)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)

        self.capture_btn = QPushButton("Capture Image")
        self.capture_btn.clicked.connect(self.capture_image)
        self.capture_btn.setEnabled(False)
        button_layout.addWidget(self.capture_btn)

        left_layout.addLayout(button_layout)

        # 目标选择
        target_layout = QHBoxLayout()
        target_layout.addWidget(QLabel("Track Object:"))
        self.target_combo = QComboBox()
        self.target_combo.addItems(["apple", "banana", "orange", "person"])
        self.target_combo.currentTextChanged.connect(self.change_target)
        target_layout.addWidget(self.target_combo)
        left_layout.addLayout(target_layout)

        # 右侧：实时曲线图
        right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_widget.setLayout(right_layout)

        self.figure = plt.Figure(figsize=(6, 8))
        self.canvas = FigureCanvas(self.figure)
        right_layout.addWidget(self.canvas)

        main_layout.addWidget(left_widget)
        main_layout.addWidget(right_widget)

    def setup_plot(self):
        # 创建三个子图
        self.ax1 = self.figure.add_subplot(311)
        self.ax2 = self.figure.add_subplot(312)
        self.ax3 = self.figure.add_subplot(313)

        self.ax1.set_ylabel('X Position (px)')
        self.ax2.set_ylabel('Y Position (px)')
        self.ax3.set_ylabel('Size (px)')
        self.ax3.set_xlabel('Time (s)')

        self.figure.tight_layout()

    def update_plot(self):
        if len(self.tracking_data['time']) > 1:
            # 清空并重绘
            self.ax1.clear()
            self.ax2.clear()
            self.ax3.clear()

            times = list(self.tracking_data['time'])

            # 绘制X位置
            self.ax1.plot(times, list(self.tracking_data['x']), 'r-', linewidth=2)
            self.ax1.set_ylabel('X Position (px)')
            self.ax1.grid(True, alpha=0.3)

            # 绘制Y位置
            self.ax2.plot(times, list(self.tracking_data['y']), 'g-', linewidth=2)
            self.ax2.set_ylabel('Y Position (px)')
            self.ax2.grid(True, alpha=0.3)

            # 绘制大小（使用面积或宽度）
            sizes = [w * h for w, h in zip(self.tracking_data['width'],
                                           self.tracking_data['height'])]
            self.ax3.plot(times, sizes, 'b-', linewidth=2)
            self.ax3.set_ylabel('Area (px²)')
            self.ax3.set_xlabel('Time (s)')
            self.ax3.grid(True, alpha=0.3)

            self.figure.tight_layout()
            self.canvas.draw()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Cannot open camera")
            return

        self.is_capturing = True
        self.start_time = time.time()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.capture_btn.setEnabled(True)
        self.timer.start(30)  # 约33 FPS

    def stop_camera(self):
        self.is_capturing = False
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)

    def capture_image(self):
        if hasattr(self, 'current_frame'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
            cv2.imwrite(filename, self.current_frame)
            print(f"Image saved as {filename}")

    def change_target(self, target):
        self.target_class = target
        # 清空追踪数据
        for key in self.tracking_data:
            self.tracking_data[key].clear()

    def update_frame(self):
        if not self.is_capturing or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        self.current_frame = frame.copy()

        # YOLO检测和分割
        results = self.model(frame)[0]

        # 查找目标对象
        target_bbox = None
        target_mask = None

        if results.boxes is not None:
            for i, box in enumerate(results.boxes):
                cls = int(box.cls[0])
                class_name = self.model.names[cls]

                if class_name == self.target_class:
                    # 获取边界框
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    target_bbox = (x1, y1, x2, y2)

                    # 获取分割掩码
                    if results.masks is not None and i < len(results.masks):
                        mask = results.masks.data[i].cpu().numpy()
                        target_mask = mask

                    # 绘制边界框和标签
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name} ({box.conf[0]:.2f})"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # 绘制分割掩码
                    if target_mask is not None:
                        # 调整掩码大小到原始帧尺寸
                        mask_resized = cv2.resize(target_mask, (frame.shape[1], frame.shape[0]))
                        mask_colored = np.zeros_like(frame)
                        mask_colored[mask_resized > 0.5] = [0, 255, 0]  # 绿色半透明
                        frame = cv2.addWeighted(frame, 0.7, mask_colored, 0.3, 0)

                    # 记录追踪数据
                    current_time = time.time() - self.start_time if self.start_time else 0
                    self.tracking_data['x'].append((x1 + x2) / 2)  # 中心点X
                    self.tracking_data['y'].append((y1 + y2) / 2)  # 中心点Y
                    self.tracking_data['width'].append(x2 - x1)
                    self.tracking_data['height'].append(y2 - y1)
                    self.tracking_data['time'].append(current_time)

                    # 更新实时曲线
                    self.update_plot()
                    break  # 只追踪第一个找到的目标

        # 转换OpenCV图像为Qt格式
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, event):
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = WebcamController()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()