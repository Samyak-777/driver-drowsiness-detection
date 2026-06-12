# main.py
import sys
import argparse
from PyQt5.QtWidgets import QApplication
from src.inference.real_time_engine import DrowsinessDetectionEngine
from app.dashboard import Dashboard

def main():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection System")
    parser.add_argument("--model", type=str, default="models/research_best.pt", 
                        help="Path to trained model weights (.pt)")

    parser.add_argument("--device", type=str, default="cuda", 
                        help="Device for inference (cuda or cpu)")
    parser.add_argument("--camera", type=int, default=0, 
                        help="Webcam index")
    
    args = parser.parse_args()
    
    # 1. Initialize System Engine
    try:
        engine = DrowsinessDetectionEngine(
            model_path=args.model,
            seq_len=15,
            device=args.device
        )
    except FileNotFoundError:
        print(f"Error: Model file '{args.model}' not found.")
        print("Please train a model first or provide the correct path.")
        return
    except Exception as e:
        print(f"Error initializing engine: {e}")
        return

    # 2. Launch GUI
    app = QApplication(sys.argv)
    dashboard = Dashboard(engine)
    
    # 3. Start Inference Engine Threads
    engine.run(camera_index=args.camera)
    
    dashboard.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
