from ultralytics import YOLO

model = YOLO('fabric_defect_runs/exp1/weights/best.pt')

results = model.predict(
    source='path/to/test_image.jpg',
    conf=0.4,
    save=True,
    show_labels=True,
    show_conf=True
)

for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]
        print(f"Detected: {class_name} | Confidence: {conf:.2f}")