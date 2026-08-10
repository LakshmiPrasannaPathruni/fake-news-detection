# AI-Powered Fake News Detection System

An AI-powered web application that uses Natural Language Processing (NLP) and Machine Learning to classify news articles as **Real News** or **Fake News**.

The system preprocesses the input text, converts it into numerical features using **TF-IDF**, and uses a trained **Random Forest Classifier** to make the final prediction.

## Project Overview

Fake news can spread rapidly through online platforms and can mislead readers. This project aims to provide an automated machine learning-based system that analyzes the textual content of a news article and predicts whether it is likely to be real or fake.

The application provides:

- News article text input
- Text preprocessing using NLP
- TF-IDF feature extraction
- Machine learning classification
- Prediction confidence score
- User-friendly web interface
- Real-time prediction using Flask


## Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **NLTK** – Natural Language Processing
- **Scikit-learn** – Machine learning algorithms and evaluation
- **TF-IDF** – Text feature extraction
- **Random Forest** – Final classification model
- **Flask** – Web application framework
- **HTML** – Web page structure
- **CSS** – Web page styling
- **Joblib** – Saving and loading trained ML models

## Machine Learning Workflow

The project follows this workflow:

1. Load the Fake News and True News datasets
2. Combine and label the datasets
3. Clean and preprocess the text
4. Convert text into TF-IDF features
5. Split the data into training and testing sets
6. Train multiple machine learning models
7. Evaluate model performance
8. Compare the models
9. Select Random Forest as the final model
10. Save the trained model and TF-IDF vectorizer
11. Integrate the model with Flask
12. Predict new news articles through the web application

## Dataset

The project uses two datasets:

- `Fake.csv` – contains fake news articles
- `True.csv` – contains real news articles

The datasets were combined into a single DataFrame and assigned binary labels:

| Label | Meaning |
|------:|---------|
| 0 | Fake News |
| 1 | Real News |

After combining the datasets, the project contains **44,898 news articles**.

### Data Preprocessing

The news text is cleaned before feature extraction using the following steps:

1. Convert text to lowercase
2. Remove URLs
3. Remove HTML tags
4. Remove punctuation
5. Remove numbers
6. Remove extra spaces
7. Remove English stopwords
8. Apply Porter stemming

This preprocessing reduces unnecessary text variations and prepares the articles for machine learning.

## Model Evaluation and Comparison

Three machine learning classification algorithms were trained and evaluated using the same TF-IDF feature representation.

### Models Evaluated

1. Logistic Regression
2. Multinomial Naive Bayes
3. Random Forest Classifier

### Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 98.89% |
| Multinomial Naive Bayes | 94.68% |
| Random Forest | **99.78%** |

### Final Model Selection

Based on the evaluation results, the **Random Forest Classifier** was selected as the final model because it achieved the highest test accuracy of **99.78%** among the three evaluated models.

The Random Forest model produced the following confusion matrix on the test dataset:

[[4681   15]
 [   4 4280]]



## TF-IDF Feature Extraction

Text data cannot be directly processed by most traditional machine learning algorithms. Therefore, the preprocessed news articles are converted into numerical feature vectors using **TF-IDF (Term Frequency-Inverse Document Frequency)**.

The project uses a maximum of **5,000 TF-IDF features**.

The TF-IDF vectorizer is fitted only on the training data and then used to transform the testing data. This helps prevent information from the test set from influencing the feature extraction process.

The resulting feature matrices are:

- Training data: **35,918 samples × 5,000 features**
- Testing data: **8,980 samples × 5,000 features**

## Web Application

The trained machine learning model is integrated into a Flask web application.

Users can paste a news article into the web interface and submit it for prediction.

The application performs the following steps:

1. Receives the news article from the user.
2. Validates the input.
3. Preprocesses the article using the same NLP preprocessing used during model training.
4. Converts the processed text into TF-IDF features.
5. Passes the features to the trained Random Forest model.
6. Generates a Real News or Fake News prediction.
7. Calculates the model's prediction confidence.
8. Displays the result through the web interface.

### Input Validation

The application includes:

- Empty input validation
- Minimum input requirement of **20 words**
- Maximum input limit of **10,000 characters**

These checks help prevent invalid or excessively large inputs from being processed.

## Project Structure

```text
fake news detection/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
├── models/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── notebooks/
│   ├── FakeNewsDetection.ipynb
│   └── FakeNewsDetectionCorrected.ipynb
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── images/
        └── fake_news.png 