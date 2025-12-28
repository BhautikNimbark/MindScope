import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, 
                             QProgressBar, QHeaderView)
from PyQt6.QtCore import QTimer, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QFont

from modules.camera import Camera
from modules.detector import EmotionDetector
from modules.logger import DataLogger
from modules.analytics import Analytics

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    detection_signal = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.camera = Camera()
        self.detector = EmotionDetector(mtcnn=False) # mtcnn=False for faster performance in real-time

    def run(self):
        self.camera.start()
        while self._run_flag:
            frame = self.camera.get_frame()
            if frame is not None:
                # Detect emotions
                results = self.detector.detect_emotions(frame)
                
                # Emit signals
                self.change_pixmap_signal.emit(frame)
                self.detection_signal.emit(results)
        self.camera.stop()

    def stop(self):
        self._run_flag = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-time Emotion & Stress Monitor")
        self.setMinimumSize(1200, 800)
        
        self.logger = DataLogger()
        self.analytics = Analytics()
        self.last_results = [] # Store last results for drawing
        
        self.setup_ui()
        
        # Start Video Thread
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.detection_signal.connect(self.process_detection)
        self.thread.start()

    def setup_ui(self):
        central_widget = QWidget()
        central_widget.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Left side: Video Feed
        left_panel = QVBoxLayout()
        self.video_label = QLabel("Starting Camera...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #2c2c2c; border: 2px solid #3d3d3d; border-radius: 10px;")
        self.video_label.setFixedSize(800, 600)
        left_panel.addWidget(self.video_label)
        
        # Bottom info in left panel
        info_layout = QHBoxLayout()
        self.current_emotion_label = QLabel("Emotion: Detecting...")
        self.current_emotion_label.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        self.current_emotion_label.setStyleSheet("color: #00d2ff;")
        info_layout.addWidget(self.current_emotion_label)
        
        left_panel.addLayout(info_layout)
        main_layout.addLayout(left_panel)
        
        # Right side: Analytics & Logs
        right_panel = QVBoxLayout()
        right_panel.setSpacing(20)
        
        # Stress Indicator
        stress_label = QLabel("STRESS LEVEL")
        stress_label.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        right_panel.addWidget(stress_label)
        
        self.stress_bar = QProgressBar()
        self.stress_bar.setRange(0, 100)
        self.stress_bar.setValue(0)
        self.stress_bar.setTextVisible(True)
        self.stress_bar.setFormat("%p%")
        self.stress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #3d3d3d;
                border-radius: 15px;
                text-align: center;
                height: 35px;
                background-color: #2c2c2c;
                color: white;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ff4b2b, stop:1 #ff416c);
                border-radius: 14px;
            }
        """)
        right_panel.addWidget(self.stress_bar)
        
        # History Table
        history_label = QLabel("EMOTION LOG")
        history_label.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        right_panel.addWidget(history_label)
        
        self.table = QTableWidget(10, 3)
        self.table.setHorizontalHeaderLabels(["Timestamp", "Emotion", "Score"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: #2c2c2c;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
                gridline-color: #3d3d3d;
            }
            QHeaderView::section {
                background-color: #3d3d3d;
                color: #ffffff;
                padding: 5px;
                border: none;
            }
        """)
        right_panel.addWidget(self.table)
        
        main_layout.addLayout(right_panel)

    def update_image(self, cv_img):
        """Updates the video_label with a new opencv image and draws overlays"""
        # Draw bounding boxes and landmarks/labels
        for face in self.last_results:
            (x, y, w, h) = face['box']
            emotions = face['emotions']
            top_emotion, score = self.thread.detector.get_top_emotion(emotions)
            
            # Draw box
            cv2.rectangle(cv_img, (x, y), (x + w, y + h), (0, 210, 255), 2)
            
            # Draw text
            label = f"{top_emotion.capitalize()}: {score*100:.0f}%"
            cv2.putText(cv_img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2)

        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio)
        self.video_label.setPixmap(QPixmap.fromImage(p))

    def process_detection(self, results):
        self.last_results = results # Update for update_image to draw
        
        if not results:
            return

        # Take the first face detected
        face = results[0]
        emotions = face['emotions']
        top_emotion, confidence = self.thread.detector.get_top_emotion(emotions)
        
        # Update UI Labels
        self.current_emotion_label.setText(f"Emotion: {top_emotion.capitalize()} ({confidence*100:.1f}%)")
        
        # Log data
        self.logger.log(top_emotion, confidence)
        self.analytics.add_data(top_emotion)
        
        # Update Table
        self.update_table()
        
        # Update Stress Bar
        stress_val = self.analytics.calculate_stress_index()
        self.stress_bar.setValue(int(stress_val))

    def update_table(self):
        history = self.logger.get_history(10)
        self.table.setRowCount(len(history))
        for i, entry in enumerate(reversed(history)):
            self.table.setItem(i, 0, QTableWidgetItem(entry['timestamp']))
            self.table.setItem(i, 1, QTableWidgetItem(entry['emotion']))
            self.table.setItem(i, 2, QTableWidgetItem(f"{entry['confidence']*100:.1f}%"))

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
