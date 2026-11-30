from ultralytics import YOLO

model = YOLO("/home/lenovo6/Desktop/Interns/traffic-detection/runs/detect/train2/weights/best.pt")
metrics = model.val(data="/home/lenovo6/Desktop/Interns/traffic-detection/dataset.yaml", split="test")
