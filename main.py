from ultralytics import YOLO
import cv2

# Load model
model = YOLO(
    "D:/folder-penting/projek-saya/belajar mechine learning/deteksi objek/runs/detect/train2/weights/best.pt"
)

# Webcam (0 = webcam laptop, 1 = kamera external)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inference
    results = model(frame, conf=0.5)

    # Ambil bounding box
    boxes = results[0].boxes

    # Hitung jumlah objek (SETELAH boxes ada)
    jumlah_objek = len(boxes)

    img = frame.copy()

    # Loop setiap objek → beri nomor
    for idx, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Gambar bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Nomor objek
        text = f"{idx}"

        # Background teks
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 3)
        cv2.rectangle(
            img,
            (x1, y1 - th - 15),
            (x1 + tw + 10, y1),
            (0, 0, 0),
            -1
        )

        # Tampilkan nomor
        cv2.putText(
            img,
            text,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            3
        )

    # Tampilkan total objek
    cv2.putText(
        img,
        f"Total Terdeteksi: {jumlah_objek}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        3
    )

    cv2.imshow("Object Detection + Numbering", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()