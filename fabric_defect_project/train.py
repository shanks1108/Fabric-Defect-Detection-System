from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='fabric-defect-detection-1/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    patience=10,
    project='fabric_defect_runs',
    name='exp1'
)
