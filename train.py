from ultralytics import YOLO

# Load pretrained YOLO11 model
model = YOLO("yolo11m.pt")   # yolo11n.pt, yolo11s.pt, yolo11m.pt

# Train
results = model.train(
    data="/BCCD/data.yaml",
    epochs=50,
    patience=10,   # stop if no improvement for 10 epochs
    imgsz=640,
    batch=8,
    device=0,
    project="Blood_Cell_Detection",
    name="yolo11_bccd"
)