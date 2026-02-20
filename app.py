from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import base64
from keras.models import model_from_json

app = Flask(__name__)
CORS(app)

# Load model
with open("emotiondetector.json", "r") as f:
    model = model_from_json(f.read())
model.load_weights("emotiondetector.h5")

labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_features(image):
    image = image.reshape(1, 48, 48, 1)
    return image / 255.0

@app.route('/predict', methods=['POST'])
def predict():
    print("🔔 Request received!")

    data = request.json['image']
    image_data = base64.b64decode(data.split(',')[1])
    np_arr = np.frombuffer(image_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        print("❌ Frame is None (couldn't decode image).")
        return jsonify({'emotion': None})

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    print(f"🧠 Faces Detected: {len(faces)}")

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        img = extract_features(face)
        pred = model.predict(img)
        emotion = labels[np.argmax(pred)]
        print(f"😊 Emotion Detected: {emotion}")
        return jsonify({'emotion': emotion})
    
    print("😐 No face found.")
    return jsonify({'emotion': None})


if __name__ == '__main__':
     app.run(debug=True, port=5000)
