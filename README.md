# Machine Learning Project

## About the Project

This project is part of our Machine Learning course. As a team, we are working with different types of real-world data to explore how machine learning can solve different problems.

We selected four datasets covering three main areas: numerical data, image data, and text data (English and Arabic).

Throughout this project, we explore the datasets, prepare the data, train different machine learning models, and compare their results to understand which approaches work best for each problem.

Our goal is not just to build models, but also to understand how they work and how machine learning can be applied to real-world situations.

## Datasets and Project Tasks

We selected the following datasets for our project:

### 1. Medical Insurance Cost – Numerical Data

**Task:** Regression

We use the Medical Insurance Cost dataset to predict individual medical insurance charges based on information such as age, BMI, smoking status, gender, and number of children.

**Models:**

- Linear Regression
- KNN Regressor

**Evaluation:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Predicted vs. Actual Visualization

### 2. SMS Spam Collection – English Text

**Task:** Text Classification

This dataset contains SMS messages labeled as spam or ham (legitimate messages).

Our objective is to build a model that can recognize unwanted messages and distinguish them from normal text messages.

**Models:**

- Logistic Regression
- Linear SVM

**Evaluation:**

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 3. Arabic News Text Classification

This project classifies Arabic news articles into 7 categories using TF-IDF with Logistic Regression and Linear SVM.

#### Dataset

I used the [Sanad-AlKhaleej](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset) dataset from Kaggle. The original files were in many folders, so I put them all in one CSV file called `Sanad-AlKhaleej.csv` with two columns: `text` and `category`.

- 45,500 articles, 6,500 per category
- Categories: Culture, Finance, Medical, Politics, Religion, Sports, Tech
- 15 duplicate articles were removed, leaving 45,485

#### Project Steps

1. Load the data and check missing values and duplicates
2. Clean the text:
   - remove HTML tags, links and emails
   - remove diacritics and Tatweel
   - remove punctuation and numbers
   - normalize Arabic letters (إأآٱ to ا, ى to ي, ة to ه)
   - convert English letters to lowercase
   - remove Arabic stopwords (NLTK)
3. Split the data: 70% train, 15% validation, 15% test (stratified)
4. Choose the TF-IDF settings on the validation data
5. Tune C for both models on the validation data
6. Check for overfitting
7. Test both models one time on the test data
8. Save the models and predict new text

#### Final Settings

| Setting             | Value                         |
| ------------------- | ----------------------------- |
| TF-IDF              | single words, 50,000 features |
| Logistic Regression | C = 10                        |
| Linear SVM          | C = 1                         |

#### Results

| Model               | Accuracy | Precision | Recall | F1-score |
| ------------------- | -------- | --------- | ------ | -------- |
| Logistic Regression | 0.9805   | 0.9805    | 0.9805 | 0.9805   |
| Linear SVM          | 0.9824   | 0.9824    | 0.9824 | 0.9824   |

The Linear SVM is slightly better, but the difference is only about 13 articles out of 6,823, so the two models are almost the same.

**Overfitting:** The training accuracy is about 99.9% and the validation accuracy is about 98%, a gap of about 2 points. The test accuracy is close to the validation accuracy, so the overfitting is small.

**Mistakes:** Both models mix up Religion and Culture the most, then Tech and Medical. Sports is the easiest category (F1 about 0.995).

#### Files

| File                      | Description                                         |
| ------------------------- | --------------------------------------------------- |
| `Arabic-Text-Model.ipynb` | The full notebook                                   |
| `Sanad-AlKhaleej.csv`     | The dataset (not included, download it from Kaggle) |
| `tfidf_vectorizer.joblib` | Saved TF-IDF vectorizer                             |
| `logreg.joblib`           | Saved Logistic Regression model                     |
| `linear_svm.joblib`       | Saved Linear SVM model                              |

#### Predict New Text

Use the `predict_text` function from Step 11 of the notebook. It cleans the sentence the same way as the training data and prints the prediction of both models. If the text has no known words (for example `12345 !!!`), it says it cannot predict.

#### Limits

- The data comes from one newspaper, and the topics are easy to separate by vocabulary, so the results may be lower on harder data.
- I did not use stemming, because Arabic stemmers are slow and often cut words in the wrong place, and the accuracy is already about 98% without it.
- I tried word pairs (1,2), but they did not improve the validation accuracy, so I kept single words.

### 4. Flowers Recognition – Image Data

**Task:** Image Classification

This dataset contains images of different types of flowers. Our goal is to train models that can recognize a flower from its image and predict its category.

We work with five flower classes:

- Daisy
- Dandelion
- Rose
- Sunflower
- Tulip

**Models:**

- Logistic Regression
- KNN Classifier
- K-Means Clustering

**Evaluation:**

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Silhouette Score (for K-Means)

## Project Workflow

We follow the main steps of a machine learning project:

1. **Data Understanding:** Explore each dataset and understand its features and target values.
2. **Data Preprocessing:** Handle missing values, clean the data, encode categorical features, and prepare the datasets for training.
3. **Feature Extraction:** Convert text and images into numerical features that machine learning models can understand.
4. **Data Splitting:** Divide the data into training, validation, and testing sets.
5. **Model Training:** Train different machine learning algorithms on each dataset.
6. **Hyperparameter Tuning:** Experiment with different parameters to improve model performance.
7. **Model Evaluation:** Evaluate the models using suitable performance metrics.
8. **Model Comparison:** Compare the results and understand the strengths and weaknesses of each model.
9. **GUI Development:** Connect the trained models to a simple interface where users can try predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK
- OpenCV
- Jupyter Notebook
- Streamlit / Gradio
- Git & GitHub

## Project Structure

```text
Machine-Learning-Project/
│
├── part_a_numerical/
│   └── Medical Insurance Cost
│
├── part_b_images/
│   └── Flowers Recognition
│
├── part_c_text/
│   ├── english/
│   │   └── SMS Spam Collection
│   │
│   └── arabic/
│       └── Algerian Arabic Sentiment Analysis
│
├── gui/
│
├── models/
│
├── requirements.txt
│
└── README.md
```
