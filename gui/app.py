
import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np

from PIL import Image, ImageTk
from skimage.feature import hog


# =====================================================
# SETTINGS
# =====================================================

IMG_SIZE = (128, 128)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "..", "models", "part_b")
)


# =====================================================
# LOAD MODELS
# =====================================================

required_files = [
    "img_preprocessor.pkl",
    "img_logreg.pkl",
    "img_knn.pkl",
    "img_kmeans.pkl",
    "img_cluster_map.pkl",
    "img_classes.pkl",
    "test_data.pkl"
]

for filename in required_files:
    filepath = os.path.join(MODELS_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Missing file: {filepath}\n"
        )

preprocessor = joblib.load(
    os.path.join(MODELS_DIR, "img_preprocessor.pkl")
)

log_reg = joblib.load(
    os.path.join(MODELS_DIR, "img_logreg.pkl")
)

knn = joblib.load(
    os.path.join(MODELS_DIR, "img_knn.pkl")
)

kmeans = joblib.load(
    os.path.join(MODELS_DIR, "img_kmeans.pkl")
)

cluster_to_label = joblib.load(
    os.path.join(MODELS_DIR, "img_cluster_map.pkl")
)

class_names = joblib.load(
    os.path.join(MODELS_DIR, "img_classes.pkl")
)

test_data = joblib.load(
    os.path.join(MODELS_DIR, "test_data.pkl")
)

X_test = test_data["X_test"]
y_test = test_data["y_test"]


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(images):

    features = []

    for img in images:

        # Convert normalized RGB image to grayscale
        img_uint8 = (img * 255).astype("uint8")

        gray = cv2.cvtColor(
            img_uint8,
            cv2.COLOR_RGB2GRAY
        )

        # HOG features
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            feature_vector=True
        )

        # RGB histogram features
        hist_features = []

        for channel in range(3):

            hist, _ = np.histogram(
                img[:, :, channel],
                bins=16,
                range=(0, 1)
            )

            hist = hist.astype("float32")
            hist = hist / (hist.sum() + 1e-7)

            hist_features.extend(hist)

        combined_features = np.concatenate([
            hog_features,
            np.array(hist_features)
        ])

        features.append(combined_features)

    return np.array(features)


# =====================================================
# PREDICTION
# =====================================================

def predict_all(img_rgb):

    features = extract_features(
        np.array([img_rgb], dtype=np.float32)
    )

    transformed = preprocessor.transform(features)

    predictions = {
        "Logistic Regression": class_names[
            log_reg.predict(transformed)[0]
        ],

        "KNN": class_names[
            knn.predict(transformed)[0]
        ],

        "K-Means": class_names[
            cluster_to_label[kmeans.predict(transformed)[0]]
        ]
    }

    return predictions


# =====================================================
# DISPLAY IMAGE
# =====================================================

def display_image(img_rgb):

    global current_photo

    img_uint8 = (img_rgb * 255).clip(0, 255).astype("uint8")

    pil_image = Image.fromarray(img_uint8)

    # Increased image display size
    pil_image.thumbnail((450, 450))

    current_photo = ImageTk.PhotoImage(pil_image)

    image_label.config(image=current_photo, text="")


# =====================================================
# DISPLAY PREDICTIONS
# =====================================================

def display_predictions(predictions, actual=None):

    result_text = ""

    for model_name, prediction in predictions.items():

        result_text += f"{model_name}: {prediction}\n"

        if actual is not None:

            status = "Correct" if prediction == actual else "Incorrect"

            result_text += f"  {status}\n"

        result_text += "\n"

    if actual is not None:
        result_text += f"Actual Class: {actual}"

    results_label.config(text=result_text)


# =====================================================
# IMAGE UPLOAD
# =====================================================

def upload_image():

    filepath = filedialog.askopenfilename(
        title="Select a Flower Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not filepath:
        return

    try:

        image = Image.open(filepath).convert("RGB")

        image = image.resize(IMG_SIZE)

        img_rgb = np.array(image, dtype=np.float32) / 255.0

        display_image(img_rgb)

        predictions = predict_all(img_rgb)

        display_predictions(predictions)

    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            str(error)
        )


# =====================================================
# RANDOM TEST IMAGE
# =====================================================

def random_test_image():

    try:

        idx = random.randrange(len(X_test))

        img_rgb = X_test[idx]

        actual_label = class_names[int(y_test[idx])]

        display_image(img_rgb)

        predictions = predict_all(img_rgb)

        display_predictions(
            predictions,
            actual=actual_label
        )

    except Exception as error:

        messagebox.showerror(
            "Testing Error",
            str(error)
        )


# =====================================================
# GUI
# =====================================================

root = tk.Tk()

root.title("Flower Classification System")

# Increased window size
root.geometry("850x850")

root.resizable(False, False)

current_photo = None

title_label = tk.Label(
    root,
    text="Flower Classification",
    font=("Arial", 24, "bold")
)

title_label.pack(pady=20)


image_label = tk.Label(
    root,
    text="Select an image to classify",
    font=("Arial", 14),
    width=55,
    height=25,
    relief="groove"
)

image_label.pack(pady=10)


upload_button = tk.Button(
    root,
    text="Upload Image",
    font=("Arial", 12, "bold"),
    width=22,
    command=upload_image
)

upload_button.pack(pady=8)


random_button = tk.Button(
    root,
    text="Random Test Image",
    font=("Arial", 12, "bold"),
    width=22,
    command=random_test_image
)

random_button.pack(pady=8)


results_label = tk.Label(
    root,
    text="Predictions will appear here",
    font=("Arial", 12),
    justify="left",
    anchor="w"
)

results_label.pack(pady=20)


root.mainloop()
