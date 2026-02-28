import cv2
from deepface import DeepFace
import random
import os

# ---------------------------
# CONFIG
# ---------------------------
MEME_FOLDER = "memes"
EMOTIONS = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"]

# ---------------------------
# Initialize OpenCV Face Detection
# ---------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ---------------------------
# Open Webcam
# ---------------------------
cap = cv2.VideoCapture(0)
last_emotion = None
show_meme = False
meme_img = None

print("📸 Press SPACE to analyze emotion")
print("❌ Press Q to quit")

while cap.isOpened():
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if last_emotion:
            cv2.putText(frame, f"Emotion: {last_emotion}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Meme Scanner", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == 32 and len(faces) > 0:
        # DeepFace analysis
        try:
            analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            emotion = analysis[0]['dominant_emotion']
            print("Detected emotion:", emotion)

            meme_path = os.path.join(MEME_FOLDER, emotion if emotion in EMOTIONS else "neutral")
            meme_files = os.listdir(meme_path)
            meme_file = random.choice(meme_files)
            meme_img = cv2.imread(os.path.join(meme_path, meme_file))
            meme_img = cv2.resize(meme_img, (600, 600))

            last_emotion = emotion
            show_meme = True
        except Exception as e:
            print("Emotion analysis error:", e)

    if show_meme and meme_img is not None:
        cv2.imshow("Your Meme 😆", meme_img)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
