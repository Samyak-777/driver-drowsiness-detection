import sys
import os
import cv2

# Ensure project modules can be loaded from the main directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipelines.inference_pipeline import run_pipeline
from utils.logger import log_data
from app.webcam import WebcamStream

def main():
    print("Starting Phase 8 Real-Time System...")
    # Multi-threaded specific video capture
    cap = WebcamStream(src=0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Execute Phase 7 Pipeline
            score, ear, yawn = run_pipeline(frame)
            
            # Phase 9 Logger Execution
            log_data(ear, yawn, score)

            # Draw visual telemetry
            cv2.putText(frame, f"EAR: {ear:.2f} | Score: {score:.1f}", (20, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

            # Phase 8 Alert condition
            if score > 0.7:
                cv2.putText(frame, "DROWSY ALERT!", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            cv2.imshow("Drowsiness System", frame)

            # Esc key (27) to break loop
            if cv2.waitKey(1) == 27:
                break
    finally:
        cap.stop()
        cv2.destroyAllWindows()
        print("Application closed securely.")

if __name__ == "__main__":
    main()
