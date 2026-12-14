# Machine Learning Project

This repository brings together four small machine learning projects and a desktop app where you can try the trained models. The projects work with insurance data, flower photos, English SMS messages, and Arabic news articles. Each notebook walks through its dataset and modeling work; the app loads saved models so you can make predictions without running the notebooks.

## What you can try

| Project | What it predicts | Models used |
| --- | --- | --- |
| Insurance costs | An estimated medical insurance charge from age, sex, BMI, number of children, smoking status, and region | Linear Regression and KNN regression |
| Flower photos | One of five flower classes: daisy, dandelion, rose, sunflower, or tulip | Logistic Regression, KNN, and K-Means (with clusters mapped to flower classes) |
| English SMS | Whether a message is spam or ordinary (“ham”) | A saved text-classification pipeline described in the app as Logistic Regression + Linear SVM stacking |
| Arabic news | One of seven topics: Culture, Finance, Medical, Politics, Religion, Sports, or Tech | Logistic Regression and Linear SVM |

These are course projects and learning demonstrations. Their predictions are estimates based on the supplied training data, not professional advice or guarantees.

## Get started

Use Python 3 with pip. From the project folder, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install nltk
```

Launch the desktop app with:

```powershell
python gui/app.py
```

The app opens with three sections: numerical prediction, flower classification, and text classification. In the text section, choose English for an SMS spam check or Arabic for a news topic. For flowers, upload a JPG, JPEG, PNG, or BMP image, or choose a random example from the saved test set. The app shows predictions from each available model.

The first text prediction may take longer because the app downloads the NLTK language resources it needs. This requires an internet connection. The app uses Tkinter, which is included with many Python installations; on some Linux systems it must be installed separately through the operating system's package manager.

## Explore the notebooks

Open a notebook in Jupyter to follow the analysis and training process:

- [`part_a_numerical/part_a_numerical.ipynb`](part_a_numerical/part_a_numerical.ipynb) — insurance cost regression
- [`part_b_images/part_b_images.ipynb`](part_b_images/part_b_images.ipynb) — flower image classification and clustering
- [`part_c_text/English_Text_Model/English_Text_Model.ipynb`](part_c_text/English_Text_Model/English_Text_Model.ipynb) — English SMS classification
- [`part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb`](part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb) — Arabic news classification

The notebooks cover data exploration and preparation, feature creation, model fitting, and evaluation. For the Arabic experiment, the notebook records a stratified 70% training, 15% validation, and 15% test split. Its selected TF-IDF setup uses single words and up to 50,000 features. The reported test results are 98.05% accuracy for Logistic Regression and 98.24% for Linear SVM. These figures describe that experiment's split and dataset; they are not a promise of the same performance on new sources.

## Data and saved models

The `data/` directory contains the inputs used by the project:

- `data/numerical/insurance.csv` — insurance records
- `data/images/flowers/` — flower images grouped into five class folders
- `data/text/english-dataset/SMSSpamCollection` — labeled English SMS messages
- `data/text/arabic-dataset/` — Arabic news articles, including a CSV and topic folders

The `models/` directory contains trained model files and preprocessing objects used by the app:

- `models/part_a/` — insurance preprocessor and regression models
- `models/part_b/` — image preprocessor, classifiers, cluster mapping, class names, and saved test examples
- `models/part_c/English_Model/` — English TF-IDF vectorizer and classifier
- `models/part_c/Arabic_Model/` — Arabic TF-IDF vectorizer and two classifiers

The app expects these paths relative to the repository root. If you retrain a model, save the updated artifacts to the corresponding locations or adjust the paths in `gui/app.py`.

## How the app prepares inputs

- **Insurance:** The entered values are assembled into one row, transformed by the saved preprocessor, and passed to both regression models. Results are displayed as dollar amounts.
- **Flowers:** The chosen image is converted to RGB and resized to 128 × 128 pixels. The app extracts HOG shape features and color histograms, applies the saved preprocessing step, then asks the trained models for a class. K-Means is unsupervised, so its cluster IDs are translated into flower names using the saved cluster mapping.
- **English SMS:** Text is lowercased, tokenized, stripped of English stopwords, and lemmatized before TF-IDF conversion and classification. The app also displays the model's spam probability.
- **Arabic news:** The app removes markup, links, email addresses, diacritics, punctuation, and numbers, normalizes Arabic letters, and removes Arabic stopwords. Both saved classifiers return a topic. If the text contains no vocabulary recognized by the vectorizer, the app reports that it cannot classify it.

## Repository layout

```text
.
├── data/
│   ├── images/flowers/                 # Five flower image classes
│   ├── numerical/                      # Insurance CSV
│   └── text/                           # English SMS and Arabic news
├── gui/
│   └── app.py                          # Tkinter prediction interface
├── models/
│   ├── part_a/                         # Insurance model artifacts
│   ├── part_b/                         # Flower model artifacts and test sample
│   └── part_c/                         # English and Arabic text artifacts
├── part_a_numerical/
│   └── part_a_numerical.ipynb
├── part_b_images/
│   └── part_b_images.ipynb
├── part_c_text/
│   ├── Arabic_Text_Model/
│   └── English_Text_Model/
├── requirements.txt
└── README.md
```

## Dependencies

The pinned packages are listed in [`requirements.txt`](requirements.txt). The app also needs NLTK, which is not currently listed there, so install it separately with the command above. The packages include pandas and NumPy for data handling, scikit-learn for machine learning, OpenCV and scikit-image for image features, Pillow for image display, and Jupyter-related packages for working with notebooks. The interface itself is built with Python's Tkinter library.

## Data sources and credit

The Arabic news collection is Sanad-AlKhaleej; the Arabic notebook links to its [Kaggle dataset page](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset). See the dataset's page and the included data files for source and usage details. The other datasets are included under `data/`; check their accompanying source information before redistributing them.

## A note about saved models

Model files use Joblib serialization. Only load model files that you trust and that were created with compatible Python and scikit-learn versions. If loading a saved model fails after changing dependency versions, recreate the environment listed in `requirements.txt` or retrain and save the models again.
