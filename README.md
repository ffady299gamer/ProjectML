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

### 3. Algerian Arabic Sentiment Analysis – Arabic Text

**Task:** Text Classification

For the Arabic part, we selected the Algerian Arabic Sentiment Analysis dataset. It allows us to work with Arabic dialect and explore how machine learning can understand and classify opinions expressed in Arabic text.

We will apply suitable Arabic text preprocessing techniques before training our models.

**Models:**

- Logistic Regression
- Linear SVM

**Evaluation:**

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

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

## Running the Project

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_LINK
```

**2. Open the project folder**

```bash
cd Machine-Learning-Project
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the notebooks**

Open Jupyter Notebook and navigate to the corresponding project folders.

**5. Run the GUI**

```bash
streamlit run gui/app.py
```

## Final Note

This project is a learning experience that gives us the opportunity to work with different types of data, experiment with machine learning algorithms, and understand the complete process of building and evaluating machine learning models.

We believe that working with numerical data, images, and both English and Arabic text gives us a better understanding of how machine learning can be used in different real-world applications.

---

