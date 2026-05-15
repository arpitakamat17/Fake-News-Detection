# Fake News Detection System

A machine learning project to classify news articles as 'Fake' or 'Real' using Natural Language Processing (NLP) and supervised classification models.

## Project Structure

```text
Fake News Detection System/
├── data/                       # Dataset files (Fake.csv, True.csv)
├── models/                     # Saved model artifacts (.pkl)
├── Fake_News_Detection_System.ipynb # Main exploration and training notebook
├── evaluate_fake_news.py       # Script for model evaluation and persistence
└── project_report.html         # Visual report of results
```

## Dataset

The project uses the "Fake and Real News Dataset" from Kaggle.
- **Fake.csv**: Articles identified as fake news.
- **True.csv**: Articles identified as real news.

## Methodology

1.  **Text Preprocessing**: Cleaning text (removing punctuation, lowercase, stopword removal).
2.  **Feature Extraction**: TF-IDF Vectorization to convert text into numerical features.
3.  **Modeling**: Evaluates multiple classifiers including:
    - Logistic Regression
    - Linear SVC
    - Random Forest Classifier
4.  **Evaluation**: Uses Accuracy, Precision, Recall, and F1-Score.

## How to Run

### 1. Prerequisites
Ensure you have the required libraries installed:
```bash
pip install pandas scikit-learn matplotlib seaborn wordcloud
```

### 2. Run Evaluation Script
To train and evaluate models using the CLI:
```bash
python evaluate_fake_news.py --model linearsvc
```

### 3. Run Notebook
Open `Fake_News_Detection_System.ipynb` in Jupyter or VS Code to see the full analysis pipeline.
