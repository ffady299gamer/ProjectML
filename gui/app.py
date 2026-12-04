import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
from skimage.feature import hog

# ---------- settings (must match the notebook) ----------
IMG_SIZE = (128, 128)
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

# ---------- load saved models ----------
preprocessor = joblib.load(os.path.join(MODELS_DIR, "img_preprocessor.pkl"))
log_reg = joblib.load(os.path.join(MODELS_DIR, "img_logreg.pkl"))
knn = joblib.load(os.path.join(MODELS_DIR, "img_knn.pkl"))
kmeans = joblib.load(os.path.join(MODELS_DIR, "img_kmeans.pkl"))
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "part_b")
class_names = joblib.load(os.path.join(MODELS_DIR, "img_classes.pkl"))


# ---------- same feature extraction as the notebook ----------
def extract_features(images):
    features = []
    for img in images:
        gray = cv2.cvtColor((img * 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
        hog_feat = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), block_norm="L2-Hys")

        color_feat = []
        for ch in range(3):
            hist, _ = np.histogram(img[:, :, ch], bins=16, range=(0, 1))
            color_feat.extend(hist / hist.sum())

        features.append(np.concatenate([hog_feat, color_feat]))
    return np.array(features)


def load_image(path):
    # imdecode + fromfile also works with paths that contain Arabic / special characters
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read this file as an image.")
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype("float32") / 255.0


def predict_all(img_rgb):
    z = preprocessor.transform(extract_features(np.array([img_rgb])))
    return {
        "Logistic Regression": class_names[log_reg.predict(z)[0]],
        "KNN": class_names[knn.predict(z)[0]],
        "K-Means": class_names[cluster_to_label[kmeans.predict(z)[0]]],
    }


# ---------- GUI ----------
def choose_image():
    path = filedialog.askopenfilename(
        title="Select a flower image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")],
    )
    if not path:
        return
    try:
        preds = predict_all(load_image(path))
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return

    shown = ImageTk.PhotoImage(Image.open(path).convert("RGB").resize((256, 256)))
    panel.configure(image=shown)
    panel.image = shown  # keep a reference so it is not garbage collected
    result.config(text="\n".join(f"{name}: {label}" for name, label in preds.items()))


root = tk.Tk()
root.title("Flower Classifier")

tk.Button(root, text="Select Image", command=choose_image).pack(pady=10)
panel = tk.Label(root)
panel.pack()
result = tk.Label(root, text="", font=("Arial", 12), justify="left")
result.pack(pady=10)

root.mainloop()