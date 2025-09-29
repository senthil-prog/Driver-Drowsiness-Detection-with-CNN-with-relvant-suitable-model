import cv2
import numpy as np
from tensorflow.keras.models import load_model
from utils import detect_eyes

IMG_SIZE = 64
model = load_model('model/drowsiness_cnn.h5')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    eyes = detect_eyes(frame)
    label = "Alert"

    for eye in eyes:
        try:
            eye_resized = cv2.resize(eye, (IMG_SIZE, IMG_SIZE))
            eye_input = np.expand_dims(eye_resized, axis=0) / 255.0

            prediction = model.predict(eye_input)
            if prediction < 0.5:
                label = "Drowsy"
                break
        except:
            continue

    color = (0, 255, 0) if label == "Alert" else (0, 0, 255)
    cv2.putText(frame, f"Status: {label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
