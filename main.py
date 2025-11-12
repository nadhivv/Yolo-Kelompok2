import os
import time
import numpy as np
from PIL import Image
from ultralytics import YOLO
from roboflow import Roboflow
import torch

# ===== KONFIGURASI =====
EPOCHS = 30
PATIENCE = 10
IMG_SIZE = 640
PROJECT_NAME = "Garbage_YOLO"
MODEL_NAME = "yolov8n.pt"

# ===== DOWNLOAD DATASET DARI ROBOFLOW =====
rf = Roboflow(api_key="W6ewwZoJ928nmwhO0YIC")
project = rf.workspace("james-qidui").project("garbage-lzfii")
version = project.version(4)
dataset = version.download("yolov8")

DATASET_DIR = dataset.location
print("\n=== CEK LOKASI DATASET ===")
print("Dataset disimpan di:", DATASET_DIR)

data_yaml_path = os.path.join(DATASET_DIR, "data.yaml")

# Pastikan file data.yaml ada
if not os.path.exists(data_yaml_path):
    raise FileNotFoundError(f"❌ data.yaml tidak ditemukan di: {data_yaml_path}")

# ===== TRAINING =====
print("\n🚀 Training YOLOv8 dimulai...")
start_train = time.time()

model = YOLO(MODEL_NAME)

results = model.train(
    data=data_yaml_path,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=16,
    project=PROJECT_NAME,
    name="exp_garbage",
    patience=PATIENCE,
    optimizer="Adam",
    lr0=0.0005,
    pretrained=True,
    verbose=True
)

train_time = time.time() - start_train
print(f"\n⏱️ Training selesai dalam {train_time:.2f} detik")

# ===== EVALUASI =====
print("\n=== Evaluasi Model ===")
metrics = model.val()
print(metrics)

names = model.names
NUM_CLASSES = len(names)
exp_dir = results.save_dir

# ===== TAMPILKAN CONFUSION MATRIX =====
confusion_path = os.path.join(exp_dir, "confusion_matrix.png")
if os.path.exists(confusion_path):
    print("\n📊 Confusion Matrix ditemukan.")
    try:
        # Coba impor IPython.display jika sedang di Jupyter
        from IPython.display import display
        display(Image.open(confusion_path))
    except ImportError:
        # Jika tidak di Jupyter, gunakan .show()
        Image.open(confusion_path).show()
else:
    print("⚠️ Confusion matrix belum dihasilkan oleh YOLOv8.")

# ===== EKSTRAK METRIK =====
try:
    preds = metrics.box.maps        # mAP per class
    class_precision = metrics.box.p # precision per class
    class_recall = metrics.box.r    # recall per class
    map50 = metrics.box.map50
    map95 = metrics.box.map
except AttributeError:
    print("⚠️ Tidak dapat membaca metrik box dari YOLOv8.")
    preds, class_precision, class_recall, map50, map95 = None, None, None, None, None

# ===== CETAK METRIK =====
if map50 is not None:
    print("\n=== Ringkasan Metrik ===")
    print(f"mAP50: {map50:.4f}")
    print(f"mAP50-95: {map95:.4f}")
    print(f"Mean Precision: {np.mean(class_precision):.4f}")
    print(f"Mean Recall: {np.mean(class_recall):.4f}")

# ===== TAMPILKAN HASIL TRAINING =====
results_plot_path = os.path.join(exp_dir, "results.png")
if os.path.exists(results_plot_path):
    print("\n📈 Visualisasi Training ditemukan.")
    try:
        from IPython.display import display
        display(Image.open(results_plot_path))
    except ImportError:
        Image.open(results_plot_path).show()
else:
    print("⚠️ results.png belum tersedia.")

# ===== RINGKASAN AKHIR =====
print("\n=== Ringkasan Hasil Akhir ===")
print(f"{'Metrik':<25}{'Nilai'}")
print("="*45)
if map50 is not None:
    print(f"{'mAP50':<25}{map50:.4f}")
    print(f"{'mAP50-95':<25}{map95:.4f}")
    print(f"{'Mean Precision':<25}{np.mean(class_precision):.4f}")
    print(f"{'Mean Recall':<25}{np.mean(class_recall):.4f}")
print(f"{'Training Time (s)':<25}{train_time:.2f}")
print("="*45)

print("\n✅ Training & Evaluasi YOLOv8 selesai!")
