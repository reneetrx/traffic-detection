from ultralytics import YOLO

# Load fresh pretrained YOLO26m weights (downloads automatically)
model = YOLO("yolo26m.pt")

model.train(
    data="dataset.yaml",
    epochs=100,
    imgsz=1024,
    optimizer="auto",   # Uses MuSGD (lr=0.01) for large runs, or AdamW for shorter runs
    cos_lr=True,        # Smooth cosine learning rate decay
    lrf=0.01,           # Decays down to 1% of initial learning rate by the end
    warmup_epochs=3.0,  # Important when starting fresh from yolo26m.pt
    batch=-1,
    device=1,
    workers=8,
    patience=30,
    mosaic=1.0,
    close_mosaic=15
)
