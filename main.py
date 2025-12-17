#%% 
# main.py
# Hand gesture recognition with TensorFlow/Keras + OpenCV
# Works with Kaggle "Hand Gesture Recognition Dataset" by Barnabas Peter.

import os
import cv2
import numpy as np
import pandas as pd
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import itertools

import tensorflow as tf
from tensorflow.keras import layers, models

# ================== CONFIG ==================
# CHANGE THIS to your extracted Kaggle dataset path.
# Inside this folder there should be subfolders like:
# palm, fist, thumbs_up, thumbs_down, index_left, index_right, no_gesture
DATA_DIR = r"C:\Task4\hand_gesture_dataset"

IMG_SIZE = 128  # image will be resized to 128x128
TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 15

# ================== DATA LOADING ==================
def load_image_paths_and_labels(data_dir):
    classes = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    )
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    image_paths = []
    labels = []

    for cls_name in classes:
        cls_dir = os.path.join(data_dir, cls_name)
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            for path in glob(os.path.join(cls_dir, ext)):
                image_paths.append(path)
                labels.append(class_to_idx[cls_name])

    return np.array(image_paths), np.array(labels), classes


def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return img


def build_dataset(image_paths, labels):
    X = np.array([preprocess_image(p) for p in image_paths])
    y = np.array(labels)
    return X, y


print("Loading image paths...")
image_paths, labels, class_names = load_image_paths_and_labels(DATA_DIR)
print(f"Found {len(image_paths)} images in {len(class_names)} classes.")
print("Classes:", class_names)

# ================== TRAIN/VAL/TEST SPLIT ==================
X_train_paths, X_tmp_paths, y_train, y_tmp = train_test_split(
    image_paths, labels, test_size=(TEST_SIZE + VAL_SIZE),
    stratify=labels, random_state=RANDOM_STATE
)

relative_val_size = VAL_SIZE / (TEST_SIZE + VAL_SIZE)
X_val_paths, X_test_paths, y_val, y_test = train_test_split(
    X_tmp_paths, y_tmp, test_size=(1 - relative_val_size),
    stratify=y_tmp, random_state=RANDOM_STATE
)

print("Building numpy datasets (this may take a bit)...")
X_train, y_train = build_dataset(X_train_paths, y_train)
X_val, y_val = build_dataset(X_val_paths, y_val)
X_test, y_test = build_dataset(X_test_paths, y_test)

print("Shapes:")
print("Train:", X_train.shape, y_train.shape)
print("Val:  ", X_val.shape, y_val.shape)
print("Test: ", X_test.shape, y_test.shape)

# ================== MODEL ==================
def create_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


model = create_model((IMG_SIZE, IMG_SIZE, 3), len(class_names))
model.summary()

# ================== TRAINING ==================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ================== EVALUATION ==================
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# ================== CONFUSION MATRIX PLOT ==================
cm = confusion_matrix(y_test, y_pred)

def plot_confusion_matrix(cm, classes, normalize=False, title="Confusion matrix"):
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()

plot_confusion_matrix(cm, class_names, normalize=False,
                      title="Confusion Matrix - Hand Gestures")

# ================== SAVE MODEL ==================
MODEL_PATH = "hand_gesture_cnn.keras"
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# ================== REAL-TIME WEBCAM DEMO ==================
def predict_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img, verbose=0)
    class_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    return class_idx, confidence


def run_webcam_demo():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Define a region of interest (ROI) on the right side
        h, w, _ = frame.shape
        x1, y1 = w - 300, 100
        x2, y2 = w - 20, 380
        roi = frame[y1:y2, x1:x2]

        # Draw ROI rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if roi.size != 0:
            cls_idx, conf = predict_frame(roi)
            label = f"{class_names[cls_idx]} ({conf:.2f})"

            # Put label above ROI
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Hand Gesture Recognition", frame)

        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# Uncomment this line if you want the webcam demo to start
# automatically after training and evaluation:
if __name__ == "__main__":
    # Train, evaluate, plot have already run above
    run_webcam_demo()

