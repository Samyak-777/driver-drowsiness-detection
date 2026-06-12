# app/dashboard.py
from PyQt5.QtWidgets import (QMainWindow, QWidget, QLabel,
                                QVBoxLayout, QHBoxLayout, QProgressBar)
from PyQt5.QtCore import QTimer, pyqtSignal, QObject, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor
import numpy as np
import cv2
import pygame
import os

class Signals(QObject):
    """Bridge: allows Consumer Thread to safely update GUI (main thread only)."""
    new_result = pyqtSignal(dict)

class Dashboard(QMainWindow):
    """
    Real-time monitoring dashboard.
    Critical design constraint: PyQt5 GUI elements MUST only be updated from the
    main thread. Worker threads use Signal-Slot to safely pass data across.
    """

    def __init__(self, engine):
        super().__init__()
        self.engine  = engine
        self.signals = Signals()
        self.signals.new_result.connect(self._on_new_result)

        # Initialize audio alarm
        try:
            pygame.mixer.init()
            # Ensure assets folder exists or use a default
            alarm_path = os.path.join("assets", "alarm.wav")
            if os.path.exists(alarm_path):
                self.alarm = pygame.mixer.Sound(alarm_path)
            else:
                self.alarm = None
                print("Warning: assets/alarm.wav not found. Audio alert disabled.")
        except Exception as e:
            print(f"Warning: pygame mixer init failed: {e}")
            self.alarm = None

        self.alarm_playing = False
        self._build_ui()

        # Poll result queue at 30 Hz (every 33ms)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_queue)
        self.timer.start(33)

    def _build_ui(self):
        self.setWindowTitle("Driver Drowsiness Detection System")
        self.setMinimumSize(1000, 700)
        self.setStyleSheet("background-color: #1a1a2e; color: #e0e0e0; font-family: Consolas;")

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Left panel: live video feed
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid #0f3460;")
        self.video_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.video_label)

        # Right panel: metrics
        metrics_panel = QWidget()
        metrics_layout = QVBoxLayout(metrics_panel)

        self.alert_banner = QLabel("⚠ DROWSINESS DETECTED")
        self.alert_banner.setFont(QFont("Consolas", 20, QFont.Bold))
        self.alert_banner.setStyleSheet("color: #ff4444; background: #3a0000; padding: 10px;")
        self.alert_banner.setAlignment(Qt.AlignCenter)
        self.alert_banner.hide()
        metrics_layout.addWidget(self.alert_banner)

        for attr, label_text in [
            ("ear_label",     "EAR (Eye Aspect Ratio)"),
            ("mar_label",     "MAR (Mouth Aspect Ratio)"),
            ("perclos_label", "PERCLOS (60s window)"),
            ("pitch_label",   "Head Pitch (degrees)"),
            ("score_label",   "Drowsiness Score")
        ]:
            container = QWidget()
            layout    = QVBoxLayout(container)
            title     = QLabel(label_text)
            title.setStyleSheet("color: #8888aa; font-size: 12px;")
            value     = QLabel("—")
            value.setFont(QFont("Consolas", 18, QFont.Bold))
            value.setStyleSheet("color: #00e5ff;")
            layout.addWidget(title)
            layout.addWidget(value)
            metrics_layout.addWidget(container)
            setattr(self, attr, value)

        main_layout.addWidget(metrics_panel)

    def _poll_queue(self):
        """Called every 33ms. Drains result queue and emits signals."""
        try:
            result = self.engine.result_queue.get_nowait()
            self.signals.new_result.emit(result)
        except Exception:
            pass

    def _on_new_result(self, data: dict):
        """Update all GUI elements with new inference result. Main thread only."""
        # Video frame
        frame_bgr = data["frame"]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch  = frame_rgb.shape
        qt_image  = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_image).scaled(640, 480, Qt.KeepAspectRatio))

        # Metric labels
        self.ear_label.setText(f"{data['ear']:.3f}")
        self.mar_label.setText(f"{data['mar']:.3f}")
        self.perclos_label.setText(f"{data['perclos']:.1f}%")
        self.pitch_label.setText(f"{data['pitch']:.1f}°")

        score = data["dl_score"]
        self.score_label.setText(f"{score * 100:.1f}%")
        color = "#ff4444" if score > 0.65 else "#ffaa00" if score > 0.35 else "#00e5ff"
        self.score_label.setStyleSheet(f"color: {color}; font-size: 22px; font-weight: bold;")

        # Alert banner + audio alarm
        if data["alert"]:
            self.alert_banner.show()
            if self.alarm and not self.alarm_playing:
                self.alarm.play(-1)  # Loop
                self.alarm_playing = True
        else:
            self.alert_banner.hide()
            if self.alarm and self.alarm_playing:
                self.alarm.stop()
                self.alarm_playing = False

    def closeEvent(self, event):
        self.engine.stop()
        if self.alarm:
            self.alarm.stop()
        event.accept()
