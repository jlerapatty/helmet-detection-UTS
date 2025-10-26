from roboflow import Roboflow
from pathlib import Path
rf = Roboflow(api_key="jVvL0cGaIBmXec9rKpiS")
project = rf.workspace("rocksolid").project("helmet-detection-d0cib")
version = project.version(1)
dataset = version.download("yolov8")
# Lokasi data.yaml langsung dari folder dataset
data_yaml = str(Path(dataset.location) / "data.yaml")
print("Using data.yaml:", data_yaml)

# train_helmet.py
from pathlib import Path
from ultralytics import YOLO
import torch, multiprocessing as mp

# --- tentukan data.yaml (pakai path yang sudah kamu pakai sebelumnya) ---
DATA_YAML = r"C:\Users\natha\Helmet-Detection.-1\data.yaml"  # ganti jika beda

def main():
    print("CUDA available:", torch.cuda.is_available())
    model = YOLO("yolov8n.pt")  # bisa diganti 'yolov8s.pt' nanti
    results = model.train(
        data=DATA_YAML,
        imgsz=640,
        epochs=80,
        batch=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,              # << penting untuk Spyder/Windows
        patience=10,
        name="helmet_yolov8n3"
    )
    print("Selesai. Weights:", results.save_dir)

if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()


