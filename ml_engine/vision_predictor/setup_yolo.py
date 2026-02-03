from ultralytics import YOLO
import os
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_DIR = os.path.join(SCRIPT_DIR, "../../backend/app/models")

def setup_yolo():
    print("🚀 Initializing YOLOv8...")
    
    # This downloads the 'n' (nano) model automatically
    # It is fast and small, perfect for this demo
    model = YOLO("yolov8n.pt") 
    
    if not os.path.exists(MODEL_SAVE_DIR): os.makedirs(MODEL_SAVE_DIR)
    
    # The download happens in current dir, we move it to backend
    src = "yolov8n.pt"
    dst = os.path.join(MODEL_SAVE_DIR, "yolov8n.pt")
    
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"💾 YOLO Model moved to: {dst}")
    else:
        # Sometimes it saves differently, safeguard
        model.save(dst)
        print(f"💾 YOLO Model saved to: {dst}")

if __name__ == "__main__":
    setup_yolo()