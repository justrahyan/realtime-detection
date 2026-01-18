from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO('yolov8n.pt')

# Load webcam
cap = cv2.VideoCapture(0)

# Loop untuk membaca frame dari webcam
while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Deteksi objek pada frame
    results = model(frame)

    # Plot hasil deteksi ke frame (bounding box + label)
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Realtime Detection", annotated_frame)

    # tekan 'q' untuk keluar dari loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
