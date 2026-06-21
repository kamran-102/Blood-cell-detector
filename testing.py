from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2

# Load trained model
model = YOLO("Model/best_model.pt")

# Image path
image_path = "test image.jpg"

# Run inference
results = model.predict(
    source=image_path,
    conf=0.25,
    imgsz=640
)

# -------------------------------
# Original annotated image
# -------------------------------
full_img = results[0].plot()

# -------------------------------
# WBC-only image
# -------------------------------
original = cv2.imread(image_path)
wbc_img = original.copy()

names = model.names
wbc_count = 0

for box in results[0].boxes:

    cls_id = int(box.cls[0])
    label = names[cls_id]
    conf = float(box.conf[0])

    # Only keep WBC detections
    if label == "WBC":

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(
            wbc_img,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        cv2.putText(
            wbc_img,
            f"WBC {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        wbc_count += 1

# Convert BGR -> RGB for matplotlib
full_img = cv2.cvtColor(full_img, cv2.COLOR_BGR2RGB)
wbc_img = cv2.cvtColor(wbc_img, cv2.COLOR_BGR2RGB)

# -------------------------------
# Display
# -------------------------------
plt.figure(figsize=(18,8))

plt.subplot(1,2,1)
plt.imshow(full_img)
plt.axis("off")
plt.title("All Detected Cells")

plt.subplot(1,2,2)
plt.imshow(wbc_img)
plt.axis("off")
plt.title(f"WBC Only (Count = {wbc_count})")

plt.show()