import os
import re
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from skimage.feature import hog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models"))
IMG_SIZE = (128, 128)


_cache = {}


def load(key, *path):
    """joblib.load with caching. path is relative to the models folder."""
    if key not in _cache:
        full = os.path.join(MODELS_DIR, *path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"Missing file:\n{full}")
        _cache[key] = joblib.load(full)
    return _cache[key]


# =====================================================
# NUMERICAL (insurance charges)
# =====================================================
def predict_numerical(age, sex, bmi, children, smoker, region):
    row = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }])
    pre = load("num_pre", "part_a", "num_preprocessor.joblib")
    lr = load("num_lr", "part_a", "num_linear.joblib")
    knn = load("num_knn", "part_a", "num_knn.joblib")
    z = pre.transform(row)
    return {
        "Linear Regression": float(lr.predict(z)[0]),
        "KNN": float(knn.predict(z)[0]),
    }


# =====================================================
# IMAGE (flowers)
# =====================================================
def extract_features(images):
    features = []
    for img in images:
        gray = cv2.cvtColor((img * 255).astype("uint8"), cv2.COLOR_RGB2GRAY)
        hog_feat = hog(gray, orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), feature_vector=True)
        hist_feat = []
        for ch in range(3):
            hist, _ = np.histogram(img[:, :, ch], bins=16, range=(0, 1))
            hist = hist.astype("float32")
            hist_feat.extend(hist / (hist.sum() + 1e-7))
        features.append(np.concatenate([hog_feat, np.array(hist_feat)]))
    return np.array(features)


def predict_image(img_rgb):
    pre = load("img_pre", "part_b", "img_preprocessor.pkl")
    lr = load("img_lr", "part_b", "img_logreg.pkl")
    knn = load("img_knn", "part_b", "img_knn.pkl")
    km = load("img_km", "part_b", "img_kmeans.pkl")
    cmap = load("img_map", "part_b", "img_cluster_map.pkl")
    names = load("img_names", "part_b", "img_classes.pkl")

    z = pre.transform(extract_features(np.array([img_rgb], dtype=np.float32)))
    return {
        "Logistic Regression": names[lr.predict(z)[0]],
        "KNN": names[knn.predict(z)[0]],
        "K-Means": names[cmap[km.predict(z)[0]]],
    }


# =====================================================
# TEXT - ENGLISH (spam / ham)
# =====================================================
_en = {}


def _english_tools():
    if not _en:
        import nltk
        from nltk.corpus import stopwords
        from nltk.tokenize import RegexpTokenizer
        from nltk.stem import WordNetLemmatizer
        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
        _en["stop"] = set(stopwords.words("english"))
        _en["tok"] = RegexpTokenizer(r"[a-z]+")
        _en["lem"] = WordNetLemmatizer()
    return _en


def clean_english(text):
    t = _english_tools()
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    words = t["tok"].tokenize(text)
    words = [w for w in words if w not in t["stop"] and len(w) > 1]
    words = [t["lem"].lemmatize(w) for w in words]
    return " ".join(words)

def validate_english(text, tfidf):
    text = text.strip()
    if not text:
        return None, "Please enter a message."
    
    if any(ch.isalpha() and not ch.isascii() for ch in text):
        return None, "Only English messages are supported."

    if any(ch.isdigit() for ch in text):
        return None, "Numbers are not allowed."

    cleaned = clean_english(text)
    if not cleaned:
        return None, "Please enter an English message, not only numbers or symbols."

    X = tfidf.transform([cleaned])
    if X.nnz == 0:
        return None, "The message has no words the model recognizes."

    return X, ""

def predict_english(text):
    tfidf = load("en_tfidf", "part_c", "English_Model", "tfidf.joblib")
    model = load("en_model", "part_c", "English_Model", "model.joblib")
    X, error = validate_english(text, tfidf)
    if X is None:
        return {"Invalid input": error}

    prob = model.predict_proba(X)[0, 1]
    label = "SPAM" if model.predict(X)[0] == 1 else "HAM (not spam)"
    return {"Stacking (LR + SVM)": f"{label} ({prob:.0%} spam)"}


# =====================================================
# TEXT - ARABIC (news category)
# =====================================================
_ar = {}


def normalize_letters(t):
    t = re.sub(r"[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي")
    t = t.replace("ة", "ه")
    return t


def clean_arabic(text):
    if "stop" not in _ar:
        import nltk
        from nltk.corpus import stopwords
        nltk.download("stopwords", quiet=True)
        _ar["stop"] = {normalize_letters(w) for w in stopwords.words("arabic")}

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]", "", text)
    text = re.sub(r"[\W\d_]+", " ", text)
    text = re.sub(r"[A-Za-z]+", " ", text)
    text = normalize_letters(text)
    text = text.lower()
    words = [w for w in text.split() if w not in _ar["stop"]]
    return " ".join(words)


def predict_arabic(text):
    tfidf = load("ar_tfidf", "part_c", "Arabic_Model", "tfidf_vectorizer.joblib")
    lr = load("ar_lr", "part_c", "Arabic_Model", "logreg.joblib")
    svm = load("ar_svm", "part_c", "Arabic_Model", "linear_svm.joblib")
    X = tfidf.transform([clean_arabic(text)])
    if X.nnz == 0:
        raise ValueError("No known words in this text, so it cannot be predicted.")
    return {
        "Logistic Regression": lr.predict(X)[0],
        "Linear SVM": svm.predict(X)[0],
    }


# =====================================================
# GUI
# =====================================================
TITLE_FONT = ("Arial", 24, "bold")
BTN_FONT = ("Arial", 14, "bold")
TXT_FONT = ("Arial", 12)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Machine Learning Project")
        self.geometry("900x800")
        self.resizable(False, False)

        container = tk.Frame(self)
        container.pack(fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.panels = {}
        for P in (HomePanel, NumericalPanel, ImagePanel, TextPanel):
            panel = P(container, self)
            self.panels[P.__name__] = panel
            panel.grid(row=0, column=0, sticky="nsew")
        self.show("HomePanel")

    def show(self, name):
        self.panels[name].tkraise()


class HomePanel(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        tk.Label(self, text="Machine Learning Project",
                 font=("Arial", 30, "bold")).pack(pady=(120, 60))
        for text, target in (("Numerical Model", "NumericalPanel"),
                             ("Image Model", "ImagePanel"),
                             ("Text Model", "TextPanel")):
            tk.Button(self, text=text, font=BTN_FONT, width=24, height=2,
                      command=lambda t=target: app.show(t)).pack(pady=15)


class BasePanel(tk.Frame):
    """Title + Back button shared by all panels."""
    def __init__(self, parent, app, title):
        super().__init__(parent)
        self.app = app
        tk.Button(self, text="← Back", font=TXT_FONT,
                  command=lambda: app.show("HomePanel")).pack(anchor="w", padx=15, pady=10)
        tk.Label(self, text=title, font=TITLE_FONT).pack(pady=10)

    def show_result(self, label, results):
        label.config(text="\n".join(f"{k}: {v}" for k, v in results.items()))


class NumericalPanel(BasePanel):
    def __init__(self, parent, app):
        super().__init__(parent, app, "Insurance Charges Prediction")
        form = tk.Frame(self)
        form.pack(pady=20)

        self.age = tk.StringVar(value="25")
        self.bmi = tk.StringVar(value="25.5")
        self.children_var = tk.StringVar(value="0")
        self.sex = tk.StringVar(value="male")
        self.smoker = tk.StringVar(value="no")
        self.region = tk.StringVar(value="southeast")

        rows = [
            ("Age", ttk.Entry(form, textvariable=self.age, width=22)),
            ("Sex", ttk.Combobox(form, textvariable=self.sex, width=20, state="readonly",
                                 values=["male", "female"])),
            ("BMI", ttk.Entry(form, textvariable=self.bmi, width=22)),
            ("Children", ttk.Entry(form, textvariable=self.children_var, width=22)),
            ("Smoker", ttk.Combobox(form, textvariable=self.smoker, width=20, state="readonly",
                                    values=["yes", "no"])),
            ("Region", ttk.Combobox(form, textvariable=self.region, width=20, state="readonly",
                                    values=["northeast", "northwest", "southeast", "southwest"])),
        ]
        for i, (name, widget) in enumerate(rows):
            tk.Label(form, text=name, font=TXT_FONT, anchor="w", width=10).grid(row=i, column=0, pady=6)
            widget.grid(row=i, column=1, pady=6)

        tk.Button(self, text="Predict", font=BTN_FONT, width=20,
                  command=self.predict).pack(pady=15)
        self.result = tk.Label(self, text="", font=("Arial", 14), justify="left")
        self.result.pack(pady=10)

    def predict(self):
        try:
            res = predict_numerical(int(self.age.get()), self.sex.get(), float(self.bmi.get()),
                                    int(self.children_var.get()), self.smoker.get(), self.region.get())
            self.result.config(text="\n".join(f"{k}: ${v:,.2f}" for k, v in res.items()))
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))


class ImagePanel(BasePanel):
    def __init__(self, parent, app):
        super().__init__(parent, app, "Flower Classification")
        self.photo = None
        self.image_label = tk.Label(self, text="Select an image to classify", font=TXT_FONT,
                                    width=50, height=18, relief="groove")
        self.image_label.pack(pady=10)
        tk.Button(self, text="Upload Image", font=BTN_FONT, width=22,
                  command=self.upload).pack(pady=6)
        tk.Button(self, text="Random Test Image", font=BTN_FONT, width=22,
                  command=self.random_test).pack(pady=6)
        self.result = tk.Label(self, text="", font=TXT_FONT, justify="left")
        self.result.pack(pady=10)

    def display(self, img_rgb):
        pil = Image.fromarray((img_rgb * 255).clip(0, 255).astype("uint8"))
        pil.thumbnail((380, 380))
        self.photo = ImageTk.PhotoImage(pil)
        self.image_label.config(image=self.photo, text="", width=380, height=380)

    def upload(self):
        path = filedialog.askopenfilename(
            title="Select a Flower Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE)
            img_rgb = np.array(img, dtype=np.float32) / 255.0
            self.display(img_rgb)
            self.show_result(self.result, predict_image(img_rgb))
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))

    def random_test(self):
        try:
            data = load("img_test", "part_b", "test_data.pkl")
            idx = random.randrange(len(data["X_test"]))
            img_rgb = data["X_test"][idx]
            actual = load("img_names", "part_b", "img_classes.pkl")[int(data["y_test"][idx])]
            self.display(img_rgb)
            preds = predict_image(img_rgb)
            lines = [f"{k}: {v}  ({'Correct' if v == actual else 'Incorrect'})"
                     for k, v in preds.items()]
            self.result.config(text="\n".join(lines) + f"\nActual Class: {actual}")
        except Exception as e:
            messagebox.showerror("Testing Error", str(e))


class TextPanel(BasePanel):
    def __init__(self, parent, app):
        super().__init__(parent, app, "Text Classification")
        self.lang = tk.StringVar(value="English")

        choice = tk.Frame(self)
        choice.pack(pady=5)
        for lang in ("English", "Arabic"):
            tk.Radiobutton(choice, text=lang, value=lang, variable=self.lang,
                           font=BTN_FONT, indicatoron=False, width=14,
                           command=self.on_lang).pack(side="left", padx=8)

        self.hint = tk.Label(self, font=TXT_FONT)
        self.hint.pack(pady=8)
        self.box = tk.Text(self, width=70, height=10, font=("Arial", 13), wrap="word")
        self.box.pack(pady=5)
        tk.Button(self, text="Classify", font=BTN_FONT, width=20,
                  command=self.classify).pack(pady=10)
        self.result = tk.Label(self, text="", font=("Arial", 14), justify="left")
        self.result.pack(pady=10)
        self.on_lang()

    def on_lang(self):
        self.result.config(text="")
        if self.lang.get() == "English":
            self.hint.config(text="Type an SMS message (spam / not spam)")
            self.box.tag_configure("dir", justify="left")
        else:
            self.hint.config(text="Type an Arabic news text (category)")
            self.box.tag_configure("dir", justify="right")
        self.box.tag_add("dir", "1.0", "end")

    def classify(self):
        text = self.box.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty", "Please type some text first.")
            return
        try:
            fn = predict_english if self.lang.get() == "English" else predict_arabic
            self.show_result(self.result, fn(text))
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))


if __name__ == "__main__":
    App().mainloop()
