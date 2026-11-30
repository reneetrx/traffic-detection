from ultralytics import YOLO

# Load fresh pretrained YOLO26m weights (downloads automatically)
model = YOLO("/home/lenovo6/Desktop/Interns/traffic-detection/runs/detect/train/weights/best.pt")

model.train(
    data="dataset.yaml",
    epochs=50,
    imgsz=640,
    optimizer="auto",   # Uses MuSGD (lr=0.01) for large runs, or AdamW for shorter runs
    cos_lr=True,        # Smooth cosine learning rate decay
    lrf=0.01,           # Decays down to 1% of initial learning rate by the end
    batch=64,
    device=[0, 1],
    workers=8,
    patience=30,
    mosaic=1.0,
    close_mosaic=15
)
