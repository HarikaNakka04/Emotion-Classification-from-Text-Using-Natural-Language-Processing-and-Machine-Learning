
# Emotion Classification from Text Using NLP and Machine Learning

## Project Overview

This project identifies human emotions from text using Natural Language Processing (NLP) and Machine Learning techniques.

The model analyzes text inputs and classifies them into different emotion categories such as Joy, Sadness, Anger, Fear, Love, and Surprise.

## Problem Statement

People express different emotions through text messages, social media posts, comments, and online conversations.

Manually identifying emotions from large amounts of text is difficult and time-consuming.

This project uses NLP and Machine Learning to automatically identify and classify emotions expressed in textual data.

## Objectives

- Analyze textual data.
- Perform text cleaning and preprocessing.
- Convert text into numerical features using TF-IDF.
- Identify emotions from text.
- Train a Machine Learning classification model.
- Evaluate model performance.
- Predict emotions for new text inputs.

## Dataset

The dataset contains text samples and their corresponding emotion labels.

### Input Feature
- Text: A sentence or message expressing an emotion.

### Target Variable
- Emotion: The emotion associated with the given text.

### Emotion Categories
- Joy
- Sadness
- Anger
- Fear
- Love
- Surprise

Note: The actual emotion categories depend on the dataset used.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
- Joblib

## Machine Learning Algorithm

Multinomial Naive Bayes

## NLP Techniques Used

- Text Cleaning
- Lowercasing
- Removing Special Characters
- Stop Word Removal through TF-IDF
- TF-IDF Vectorization

## Project Workflow

1. Import required libraries.
2. Load the emotion dataset.
3. Perform data cleaning.
4. Preprocess textual data.
5. Explore emotion distributions.
6. Convert text into numerical features using TF-IDF.
7. Split the dataset into training and testing sets.
8. Train the Multinomial Naive Bayes classifier.
9. Predict emotions.
10. Evaluate the model using classification metrics.
11. Save the trained model.
12. Deploy the application using Streamlit.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Project Structure

Emotion-Classification/
│
├── dataset/
│   └── emotion_dataset.csv
│
├── models/
│   └── emotion_model.pkl
│
├── app.py
├── requirements.txt
└── README.md

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Expected Output

The application accepts a sentence or text message and predicts the emotion expressed in that text.

Example:

Input:
"I am extremely happy today!"

Output:
Joy

## Conclusion

This project demonstrates how Natural Language Processing and Machine Learning can be used to identify emotions from textual data.

It provides an automated approach to understanding emotional expressions in text and can be useful in social media analysis, customer feedback analysis, and conversational applications.
