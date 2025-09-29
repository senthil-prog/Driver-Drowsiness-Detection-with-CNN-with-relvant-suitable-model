import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

def detect_eyes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    eyes = []
    for (x, y, w, h) in faces:
        roi_face = frame[y:y+h, x:x+w]
        detected_eyes = eye_cascade.detectMultiScale(cv2.cvtColor(roi_face, cv2.COLOR_BGR2GRAY))

        for (ex, ey, ew, eh) in detected_eyes:
            eye = roi_face[ey:ey+eh, ex:ex+ew]
            eyes.append(eye)
    
    return eyes
