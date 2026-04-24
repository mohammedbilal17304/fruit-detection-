import cv2
import tensorflow as tf
import numpy as np
from collections import deque, Counter
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ------------------------
# Load trained model
# ------------------------
model = tf.keras.models.load_model("fruit_veg_model.keras")

# ------------------------
# Class labels (must match folder names)
# ------------------------
with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]
    print("CLASS ORDER:", class_names)

# ------------------------
# Image size (same as training)
# ------------------------
img_size = 150  # Updated to match new training size

# ------------------------
# Smoothing buffer (last 10 predictions)
# ------------------------
prediction_buffer = deque(maxlen=10)

# ------------------------
# Open webcam
# ------------------------
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        print("Webcam not working")
        break

    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Center crop to square
    h, w, _ = frame_rgb.shape
    min_dim = min(h, w)
    start_x = w // 2 - min_dim // 2
    start_y = h // 2 - min_dim // 2
    crop = frame_rgb[start_y:start_y+min_dim, start_x:start_x+min_dim]

    # Normalize

    img = cv2.resize(crop, (img_size, img_size))
    img = img.astype(np.float32)
    img_input = np.expand_dims(img, axis=0)

    # ------------------------
    # Prediction
    # ------------------------

    predictions = model.predict(img_input, verbose=0)[0]

    predicted_class_idx = np.argmax(predictions)
    predicted_label = class_names[predicted_class_idx]
    confidence = float(predictions[predicted_class_idx]) * 100


    # STEP 1: low confidence → reset
    if confidence < 65:
        smoothed_label = "No Fruit"
        prediction_buffer.clear()

    else:
        # STEP 2: add only good predictions
        prediction_buffer.append(predicted_label)

        # STEP 3: majority vote
        if len(prediction_buffer) >= 5:
            smoothed_label = Counter(prediction_buffer).most_common(1)[0][0]
        else:
            smoothed_label = "Waiting..."

    # PRINT FINAL RESULT
    print("FINAL:", smoothed_label)
    print("CONFIDENCE:", round(confidence, 1))
    # ------------------------
    # Display result on webcam
    # ------------------------
    display_conf = f"{confidence:.1f}%" if smoothed_label != "No Fruit" else ""
    text = f"{smoothed_label} {display_conf}".strip()

    # Color: green for detection, red for no fruit
    color = (0, 255, 0) if smoothed_label != "No Fruit" else (0, 0, 255)

    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, color, 2)

    cv2.imshow("Fruit & Vegetable Detector", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
cap.release()
cv2.destroyAllWindows()