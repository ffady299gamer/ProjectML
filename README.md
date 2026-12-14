# Machine Learning Project

We built this project for our machine learning course to explore how the same basic ideas work across very different kinds of data. One model estimates insurance costs from numbers, another recognizes flowers in photos, and two text classifiers work with English SMS messages and Arabic news.

We kept the experiments in notebooks so it is easy to follow how we explored the data, prepared it, and compared models. We also made a desktop app that loads the saved models, which means you can try a prediction without rerunning the training work.

> **Project report:** The detailed, designed report is available at [`report/Machine_Learning_Project_Report.pdf`](report/Machine_Learning_Project_Report.pdf). It includes the dataset details, preprocessing, model tuning, test results, confusion matrices and regression plots, GUI screenshots, and team contributions. The original screenshots are also kept in [`report/Screenshots/`](report/Screenshots/).

## What the project can do

| Part | Example input | Prediction | Models |
| --- | --- | --- | --- |
| **A — Numerical** | Age, sex, BMI, children, smoking status, and region | Estimated insurance charges in dollars | Linear Regression and KNN regression |
| **B — Images** | A flower photo | Daisy, dandelion, rose, sunflower, or tulip | Logistic Regression, KNN, and K-Means with a learned cluster-to-flower mapping |
| **C — English text** | An SMS message | Spam or ham (ordinary message) | Logistic Regression, Linear SVM, a from-scratch Logistic Regression, and a stacking ensemble |
| **C — Arabic text** | Arabic news text | Culture, Finance, Medical, Politics, Religion, Sports, or Tech | Logistic Regression and Linear SVM |

We made these models to learn and compare approaches. They can be wrong, especially when they see examples that differ from their training data, so treat their predictions as demonstrations rather than advice or guarantees.

## Run the desktop app

To try the app, open a terminal in this folder and create a virtual environment. Use a Python version that works with the packages pinned in `requirements.txt`, then install them:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

With the environment active, launch the app:

```powershell
python gui/app.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead. Tkinter is included with many Python installations; some Linux distributions package it separately, so install the matching system Tk package if the app reports that Tkinter is missing.

When the app opens, choose one of its three screens:

- **Numerical model:** Enter a person's profile and compare the Linear Regression and KNN charge estimates.
- **Image model:** Upload a JPG, JPEG, PNG, or BMP flower photo, or select a random saved test image. The app displays the three model predictions; the random test option also shows the known class.
- **Text model:** Choose English to check an SMS message for spam, or Arabic to classify a news passage. English returns the stacking model's label and spam score. Arabic returns the predictions from both classifiers.

The first text prediction may take a little longer: the app fetches the NLTK language resources it needs. That first download requires an internet connection. NLTK itself is already installed with `requirements.txt`.

## Explore the notebooks

If you want to see how the models were made, open the notebooks below in Jupyter Notebook or JupyterLab after installing the dependencies:

- [`part_a_numerical/part_a_numerical.ipynb`](part_a_numerical/part_a_numerical.ipynb) — insurance cost regression
- [`part_b_images/part_b_images.ipynb`](part_b_images/part_b_images.ipynb) — flower image classification and clustering
- [`part_c_text/English_Text_Model/English_Text_Model.ipynb`](part_c_text/English_Text_Model/English_Text_Model.ipynb) — English SMS spam detection
- [`part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb`](part_c_text/Arabic_Text_Model/Arabic-Text-Model.ipynb) — Arabic news topic classification

Start Jupyter from the project root with:

```powershell
jupyter notebook
```

Across the notebooks, we follow the same practical routine: first we look at the data, then prepare it for a model, and split it into training, validation, and test sets. We use the validation set to compare settings and save the test set for one final check. Keeping that last set separate gives us a fairer picture of how the models handle data they did not train on.

## Part A — Insurance cost regression

For Part A, we use the Medical Insurance Cost dataset to estimate the `charges` amount from six details about a person: age, sex, BMI, number of children, smoking status, and region. The CSV in this repository has **1,338 records**. The data came from the [Medical Insurance Cost dataset on Kaggle](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset).

Before fitting the models, we fill any missing numeric values with the median and scale those columns. For categories such as region, we fill missing entries with the most common value and use one-hot encoding. The result is **11 numeric features** for each record. We use 936 records for training, 201 for validation, and 201 for the final test.

We compare Linear Regression, which fits a straight-line relationship, with KNN regression, which estimates a charge from nearby examples. For KNN, we try neighbor counts from 3 to 21 and keep **k = 5**, the setting with the lowest validation RMSE. Here is how both models did on the held-out test records:

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Linear Regression | $4,130.45 | $5,586.17 | 0.7951 |
| KNN (k = 5) | **$3,602.93** | 5,840.41 | 0.7760 |

KNN is closer on a typical case by MAE, while Linear Regression has the lower RMSE and slightly higher R². The notebook includes a predicted-versus-actual plot for each model. Both can make sizeable errors, especially on expensive cases that are less common in the data.

## Part B — Flower image classification

Part B asks a simple question: can a model tell which of five flowers appears in a photo? Our labels are **daisy, dandelion, rose, sunflower, and tulip**. The local image folders contain **4,317 photos** from the [Flowers Recognition dataset on Kaggle](https://www.kaggle.com/alxmamaev/flowers-recognition).

Original image dimensions vary. In this repository they range from 134 to 1,024 pixels wide and 80 to 442 pixels high. Each image is converted to RGB and resized to **128 × 128 pixels**. The notebook extracts 1,812 features per image: 1,764 HOG shape and edge features, plus 48 color histogram values. StandardScaler and PCA are fitted on training images; PCA keeps 95% of the variance and reduces the representation to **457 features**.

We keep the class mix similar in each split: 3,021 images for training, 648 for validation, and 648 for testing. We compare six regularization values for Logistic Regression and ten neighbor counts for KNN, then choose **C = 0.001** and **k = 9** based on validation accuracy. K-Means groups photos without seeing their labels, so after clustering we name each cluster using its most common flower in the training set. We use five clusters, 10 initializations, and a fixed random seed.

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic Regression | **54.63%** | 0.53 |
| KNN (k = 9) | 39.97% | 0.36 |
| K-Means | 30.86% | 0.30 |

Logistic Regression is the strongest of the three on this test set. K-Means has a silhouette score of just **0.0234**, a sign that its groups overlap heavily. The confusion matrices in the [PDF report](report/Machine_Learning_Project_Report.pdf) show the specific mix-ups: daisies are often mistaken for other flowers, and KNN misses many roses.

## Part C — Text classification

Part C looks at two kinds of text: short English messages and longer Arabic news articles. In both cases, we use TF-IDF to turn words into numbers a model can work with, but we clean the languages differently and predict different labels.

### English SMS spam detection

For the English task, we use the [SMS Spam Collection from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). There are 5,572 messages in the original file. We remove 403 exact duplicates to avoid seeing the same message in both training and testing, leaving **5,169 messages**: 4,516 ham and 653 spam. The stratified split gives us 3,618 training, 775 validation, and 776 test messages.

We lowercase each message, remove any HTML, split it into words, drop common stopwords and one-letter tokens, and reduce words to their dictionary form (lemmatization). TF-IDF then represents single words and two-word phrases. It ignores terms appearing in fewer than two messages and keeps at most 5,000 features; the final vocabulary has **4,973 features**.

We try several C values (0.01 through 10,000) and choose the one with the best **spam F1 on validation data**. We use F1 because spam is the smaller class, and accuracy alone can hide messages the model fails to catch. Alongside the standard models, the notebook includes a small from-scratch Logistic Regression implementation and a five-fold stacking ensemble. The app uses that ensemble for its English predictions.

| Model | Test accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Scikit-learn Logistic Regression | **99.23%** | 1.0000 | **0.9388** | **0.9684** |
| Linear SVM | 98.84% | 1.0000 | 0.9082 | 0.9519 |
| Logistic Regression (from scratch) | 98.58% | 1.0000 | 0.8878 | 0.9405 |
| Stacking ensemble (used by GUI) | 98.97% | 0.9787 | 0.9388 | 0.9583 |

All four models are very good at recognizing ordinary messages, but each misses some spam. The report shows the confusion matrices and per-class precision, recall, and F1 so you can see those mistakes model by model.

### Arabic news topic classification

For Arabic news, we use [Sanad-AlKhaleej from Kaggle](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset). It has seven topics and starts with 45,500 articles, or 6,500 per topic. We remove 15 repeated article texts, leaving **45,485 articles**. The stratified split contains 31,839 training, 6,823 validation, and 6,823 test articles.

We clean the articles by removing markup, links, email addresses, diacritics, Tatweel, punctuation, and numbers. We also standardize common Arabic letter variants and remove frequent Arabic stopwords. TF-IDF uses single words, with a vocabulary capped at 50,000 features. We compare word and word-pair settings on validation data, then settle on single words. Validation selects **C = 10** for Logistic Regression and **C = 1** for Linear SVM.

The executed notebook reports:

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic Regression | 98.07% | 0.981 |
| Linear SVM | **98.24%** | **0.982** |

Both models find Sports easiest to recognize. Their most common mix-ups involve Culture and Religion. These results come from one particular test split; articles from other publishers or written in a different style may be harder to classify.

> **Saved Arabic model note:** The Arabic scores above come from the executed notebook. When checked against the notebook's stated split, the Arabic model files currently saved under `models/part_c/Arabic_Model/` produced lower accuracy (96.31% for Logistic Regression and 96.56% for Linear SVM). This means the saved files do not currently reproduce the notebook results. The report calls out this mismatch; regenerate and reconcile those artifacts before treating them as the notebook's final models.

## The desktop app's input pipeline

When you ask the app for a prediction, it prepares your input using the steps expected by the saved model:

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

| Team member | Project contribution |
| --- | --- |
| Peter Nemr | Part B — flower image model (shared with Fady Osama) |
| Fady Osama | Part B — flower image model (shared with Peter Nemr) |
| Abanoub Bassem | Part C — Arabic text model |
| Jan George | Part C — English text model |
| Gameel Ibrahem | Part A — numerical model (shared with Martin George) |
| Martin George | Part A — numerical model (shared with Gameel Ibrahem) |

## Dependencies and report generation

The packages we use are listed in [`requirements.txt`](requirements.txt): NumPy and pandas for working with data, scikit-learn for model training, OpenCV and scikit-image for photos, NLTK for text, and Jupyter and plotting tools for the notebooks. Tkinter usually comes with Python, so it is not installed through pip.

We have included the finished PDF. If you change the notebooks and want to rebuild the report, install ReportLab and run the script from the project folder:

```powershell
python -m pip install reportlab
python report/build_report.py
```

## A few practical notes

- The saved models use Joblib. Only load files from a source you trust, and keep to compatible Python and scikit-learn versions. We pin scikit-learn in `requirements.txt` because the saved files depend on it.
- Scores can change if the dataset or preprocessing changes. The report records the data splits and metrics for the experiments in this repository.
- Each public dataset has its own terms. Please check them before sharing the data or using it beyond this course project.
