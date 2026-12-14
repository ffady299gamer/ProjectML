# Machine Learning Project

This project brings together four machine learning experiments and a small desktop app for trying them out. We wanted to see how different kinds of data call for different approaches: numbers for insurance costs, pixels for flower photos, and words for English messages and Arabic news.

The notebooks show how each model was built and evaluated. The desktop app loads the saved models, so you can enter a sample and get a prediction without running the training notebooks.

> **Project report:** The detailed, designed report is available at [`report/Machine_Learning_Project_Report.pdf`](report/Machine_Learning_Project_Report.pdf). It includes the dataset details, preprocessing, model tuning, test results, confusion matrices and regression plots, GUI screenshots, and team contributions. The original screenshots are also kept in [`report/Screenshots/`](report/Screenshots/).

## What the project can do

| Part                 | Example input                                       | Prediction                                                     | Models                                                                                       |
| -------------------- | --------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **A — Numerical**    | Age, sex, BMI, children, smoking status, and region | Estimated insurance charges in dollars                         | Linear Regression and KNN regression                                                         |
| **B — Images**       | A flower photo                                      | Daisy, dandelion, rose, sunflower, or tulip                    | Logistic Regression, KNN, and K-Means with a learned cluster-to-flower mapping               |
| **C — English text** | An SMS message                                      | Spam or ham (ordinary message)                                 | Logistic Regression, Linear SVM, a from-scratch Logistic Regression, and a stacking ensemble |
| **C — Arabic text**  | Arabic news text                                    | Culture, Finance, Medical, Politics, Religion, Sports, or Tech | Logistic Regression and Linear SVM                                                           |

These are course experiments and learning tools. Predictions depend on the data used to train the models and should not be treated as professional advice or guaranteed results.

## Run the desktop app

Use a Python version compatible with the pinned packages in `requirements.txt`. From the repository root, create a virtual environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Then start the app:

```powershell
python gui/app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead. Tkinter is included with many Python installations; some Linux distributions package it separately, so install the matching system Tk package if the app reports that Tkinter is missing.

The app has three main screens:

- **Numerical model:** Enter a person's profile and compare the Linear Regression and KNN charge estimates.
- **Image model:** Upload a JPG, JPEG, PNG, or BMP flower photo, or select a random saved test image. The app displays the three model predictions; the random test option also shows the known class.
- **Text model:** Choose English to check an SMS message for spam, or Arabic to classify a news passage. English returns the stacking model's label and spam score. Arabic returns the predictions from both classifiers.

The app downloads the NLTK language resources it uses on first run, so an internet connection may be needed the first time you classify text. NLTK itself is already included in `requirements.txt`.

## Explore the notebooks

The notebooks contain the analysis and model experiments for each task. Open them from Jupyter Notebook or JupyterLab after installing the dependencies:

- [`part_a_numerical/part_a_numerical.ipynb`](part_a_numerical/part_a_numerical.ipynb) — insurance cost regression
- [`part_b_images/part_b_images.ipynb`](part_b_images/part_b_images.ipynb) — flower image classification and clustering
- [`part_c_text/English_Text_Model/English_Text_Model.ipynb`](part_c_text/English_Text_Model/English_Text_Model.ipynb) — English SMS spam detection
- [`part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb`](part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb) — Arabic news topic classification

Start Jupyter from the project root with:

```powershell
jupyter notebook
```

Each experiment follows the same broad pattern: inspect the data, clean or transform it, split it into training, validation, and test data, choose model settings with validation data, then evaluate the selected model on the held-out test set. The test set is the final check; it should not be used to choose hyperparameters.

## Part A — Insurance cost regression

The numerical experiment predicts the `charges` column in the Medical Insurance Cost dataset. The local CSV has **1,338 records** and six input fields: age, sex, BMI, number of children, smoker status, and region. The dataset source is the [Medical Insurance Cost dataset on Kaggle](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset).

Numeric inputs are median-imputed and standardized. Categorical inputs are filled with the most frequent value and one-hot encoded. Together, these transformations produce **11 model features**. The data is split into 936 training, 201 validation, and 201 test records.

The notebook compares ordinary Linear Regression with KNN regression. It tries KNN values from 3 through 21 and chooses **k = 5** because that setting has the lowest validation RMSE. On the test set:

| Model             |         MAE ↓ |    RMSE ↓ |   R² ↑ |
| ----------------- | ------------: | --------: | -----: |
| Linear Regression |     $4,130.45 | $5,586.17 | 0.7951 |
| KNN (k = 5)       | **$3,602.93** |  5,840.41 | 0.7760 |

KNN is closer on a typical case by MAE, while Linear Regression has the lower RMSE and slightly higher R². The notebook includes a predicted-versus-actual plot for each model. Both can make sizeable errors, especially on expensive cases that are less common in the data.

## Part B — Flower image classification

The image experiment recognizes five flower classes: **daisy, dandelion, rose, sunflower, and tulip**. The local folder contains **4,317 images** from the [Flowers Recognition dataset on Kaggle](https://www.kaggle.com/alxmamaev/flowers-recognition).

Original image dimensions vary. In this repository they range from 134 to 1,024 pixels wide and 80 to 442 pixels high. Each image is converted to RGB and resized to **128 × 128 pixels**. The notebook extracts 1,812 features per image: 1,764 HOG shape and edge features, plus 48 color histogram values. StandardScaler and PCA are fitted on training images; PCA keeps 95% of the variance and reduces the representation to **457 features**.

The stratified split contains 3,021 training, 648 validation, and 648 test images. Logistic Regression tests C values from 0.001 to 100; KNN tests neighbor counts from 1 to 21. The notebook selects **C = 0.001** for Logistic Regression and **k = 9** for KNN using validation accuracy. K-Means uses five clusters, 10 initializations, and a fixed random seed. Since K-Means does not learn from flower labels, each cluster is matched to its most common flower label in the training set before test evaluation.

| Model               | Test accuracy | Macro F1 |
| ------------------- | ------------: | -------: |
| Logistic Regression |    **54.63%** |     0.53 |
| KNN (k = 9)         |        39.97% |     0.36 |
| K-Means             |        30.86% |     0.30 |

Logistic Regression performs best overall, while the test silhouette score for K-Means is only **0.0234**, indicating that its clusters are not well separated. The confusion matrices in the [PDF report](report/Machine_Learning_Project_Report.pdf) show common flower mix-ups. For example, the classifiers often confuse daisies with other flowers, and KNN has particular difficulty recognizing roses.

## Part C — Text classification

Part C contains two separate text tasks. Both turn text into weighted features with TF-IDF, but they use different cleaning steps and labels.

### English SMS spam detection

The English project uses the [SMS Spam Collection from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The local file has 5,572 messages. After removing 403 exact duplicates, the notebook works with **5,169 messages**: 4,516 ham and 653 spam. A stratified split gives 3,618 training, 775 validation, and 776 test messages.

Text is lowercased, HTML is removed, words are tokenized, stopwords and one-character tokens are filtered out, and the remaining words are lemmatized. TF-IDF uses unigrams and bigrams, ignores terms found in fewer than two messages, and keeps at most 5,000 features. The learned vocabulary contains **4,973 features**.

The notebook tries C values from 0.01 to 10,000 and selects the best setting by **spam-class F1 on the validation set**, which is useful when spam is the smaller class. It also implements Logistic Regression from scratch and combines Logistic Regression and Linear SVM in a five-fold stacking model. The saved model used by the GUI is this stacking ensemble.

| Model                              | Test accuracy | Spam precision | Spam recall |    Spam F1 |
| ---------------------------------- | ------------: | -------------: | ----------: | ---------: |
| Scikit-learn Logistic Regression   |    **99.23%** |         1.0000 |  **0.9388** | **0.9684** |
| Linear SVM                         |        98.84% |         1.0000 |      0.9082 |     0.9519 |
| Logistic Regression (from scratch) |        98.58% |         1.0000 |      0.8878 |     0.9405 |
| Stacking ensemble (used by GUI)    |        98.97% |         0.9787 |      0.9388 |     0.9583 |

Ham messages are recognized very reliably, but some spam messages are missed. The full report includes confusion matrices and precision, recall, and F1 for both classes for each model.

### Arabic news topic classification

The Arabic experiment uses the [Sanad-AlKhaleej dataset on Kaggle](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset). It starts with 45,500 articles, balanced at 6,500 per topic. After removing 15 duplicate article texts, **45,485 articles** remain. The stratified split contains 31,839 training, 6,823 validation, and 6,823 test articles.

Cleaning removes markup, links, emails, diacritics, Tatweel, punctuation, and numbers; it also normalizes common Arabic letter variants and removes Arabic stopwords. TF-IDF uses single words and up to 50,000 features. Candidate n-gram ranges and vocabulary limits were compared on validation data. The selected Logistic Regression model uses **C = 10**, and the Linear SVM uses **C = 1**.

The executed notebook reports:

| Model               | Test accuracy |  Macro F1 |
| ------------------- | ------------: | --------: |
| Logistic Regression |        98.07% |     0.981 |
| Linear SVM          |    **98.24%** | **0.982** |

Sports is the easiest topic for both models. Culture and Religion account for more of their remaining mix-ups. These scores describe the notebook's test split and should not be assumed to carry over to different publishers or writing styles.

> **Saved Arabic model note:** The Arabic scores above come from the executed notebook. When checked against the notebook's stated split, the Arabic model files currently saved under `models/part_c/Arabic_Model/` produced lower accuracy (96.31% for Logistic Regression and 96.56% for Linear SVM). This means the saved files do not currently reproduce the notebook results. The report calls out this mismatch; regenerate and reconcile those artifacts before treating them as the notebook's final models.

## The desktop app's input pipeline

The app prepares new inputs in the same general way as the project models were trained:

- **Insurance:** The six entered values are arranged into one record, transformed by the saved preprocessing pipeline, then passed to both regressors. Predictions are shown in dollars.
- **Flowers:** An uploaded image is converted to RGB and resized to 128 × 128. The app extracts HOG and color histogram features, applies the saved scaler/PCA pipeline, and gets predictions from Logistic Regression, KNN, and K-Means. Cluster IDs are translated into flower names using the saved mapping.
- **English:** The message is cleaned, converted to TF-IDF features, and classified by the saved stacking model. The app displays the spam/ham result and a spam score.
- **Arabic:** The passage is cleaned and converted with the saved Arabic TF-IDF vectorizer. Logistic Regression and Linear SVM each return a topic. If the text contains no words recognized by the vectorizer, the app cannot make a prediction.

## Repository map

```text
.
├── data/
│   ├── images/flowers/                   # Flower image folders, one per class
│   ├── numerical/insurance.csv           # Insurance dataset
│   └── text/                              # SMS and Arabic news datasets
├── gui/app.py                             # Tkinter prediction app
├── models/
│   ├── part_a/                            # Insurance preprocessor and regressors
│   ├── part_b/                            # Image models, preprocessing, test sample
│   └── part_c/                            # English and Arabic text models
├── part_a_numerical/                      # Part A notebook
├── part_b_images/                         # Part B notebook
├── part_c_text/
│   ├── Arabic_Text_Model/                 # Arabic notebook
│   └── English_Text_Model/                # English notebook
├── report/
│   ├── Machine_Learning_Project_Report.pdf
│   ├── Screenshots/                       # App prediction examples
│   └── build_report.py                    # Rebuilds the PDF from notebook outputs
├── requirements.txt
└── README.md
```

The app loads model files from `models/` using paths relative to `gui/app.py`. If you retrain a model, save the matching vectorizer or preprocessor as well as the model, and keep the filenames expected by the app.

## Team contributions

| Team member    | Project contribution        |
| -------------- | --------------------------- |
| Peter Nemr     | Part B — flower image model |
| Fady Osama     | Part B — flower image model |
| Abanoub Bassem | Part C — Arabic text model  |
| Jan George     | Part C — English text model |
| Gameel Ibrahem | Part A — numerical model    |
| Martin George  | Part A — numerical model    |

## Dependencies and report generation

The pinned project packages are listed in [`requirements.txt`](requirements.txt). They include NumPy and pandas for data work, scikit-learn for the models, OpenCV and scikit-image for image processing, NLTK for text preparation, Pillow for image display, and Jupyter and plotting packages for notebook work. Tkinter is part of Python on many systems, rather than a pip package.

The finished PDF is already included. To regenerate it from the executed notebooks, install ReportLab and run the report script from the repository root:

```powershell
python -m pip install reportlab
python report/build_report.py
```

## A few practical notes

- Saved models use Joblib. Load only model files you trust, and use compatible Python and scikit-learn versions; `requirements.txt` pins scikit-learn to the version used for the saved files.
- Notebook data splits and reported results depend on the exact dataset version and preprocessing steps. The report records the specific split sizes and metrics used here.
- Public dataset pages include their own terms and licensing details. Check those terms before redistributing the datasets or using them outside this course project.
