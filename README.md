# Email Spam Classification Using Supervised Machine Learning

A machine learning project that classifies emails as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP) and supervised learning algorithms.

## Project Overview

Email spam is a common problem that affects users through unwanted advertisements, fraudulent messages, phishing attempts, and other unsolicited communications.

This project implements a supervised machine learning pipeline to analyze email text and classify messages into two categories:

- **Spam (1):** Unwanted or suspicious emails.
- **Ham (0):** Legitimate emails.

The project covers data exploration, text preprocessing, feature extraction, model training, evaluation, hyperparameter tuning, and prediction.

## Project Objectives

- Explore and analyze an email classification dataset.
- Perform text preprocessing using NLP techniques.
- Convert textual data into numerical features using TF-IDF.
- Train and compare multiple supervised machine learning algorithms.
- Evaluate model performance using classification metrics.
- Optimize model parameters using GridSearchCV.
- Save the trained model for future predictions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine learning algorithms |
| Joblib | Model persistence |
| Jupyter Notebook | Development environment |

## Machine Learning Workflow

1. **Data Loading and Inspection:** Load the email dataset and inspect its structure and class distribution.
2. **Exploratory Data Analysis:** Analyze email length, word count, class distribution, and word clouds.
3. **Text Preprocessing:** Clean email text, remove stopwords, and perform stemming.
4. **Feature Extraction:** Apply TF-IDF Vectorization to convert text into numerical features.
5. **Model Training:** Train five supervised machine learning classifiers.
6. **Model Evaluation:** Compare models using multiple classification metrics.
7. **Hyperparameter Tuning:** Apply GridSearchCV to optimize classifier parameters.
8. **Model Persistence:** Save the trained classification pipeline.
9. **Email Prediction:** Use the saved model to classify new email messages.

## Machine Learning Algorithms

The following five algorithms are implemented:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**
3. **Support Vector Machine (Linear SVM)**
4. **Random Forest Classifier**
5. **Extra Trees Classifier**

## Dataset

The dataset contains 1,000 email records with three columns:

| Column | Description |
|---|---|
| `text` | Email message content |
| `label` | Numerical class (0 = Ham, 1 = Spam) |
| `label_name` | Textual class (ham or spam) |

Class distribution:

- Ham: 500 emails
- Spam: 500 emails

**Dataset note:** The dataset is generated using predefined email templates for experimentation and model development. It should not be treated as a representative sample of real-world email traffic.

## Model Evaluation

The project evaluates the classifiers using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- 5-Fold Cross-Validation

The current notebook execution reports 1.00 (100%) for the listed evaluation metrics across all five classifiers.

These results apply to the current template-generated dataset and experimental setup. Performance should be validated using independent, realistic email datasets before considering real-world deployment.

### Visualizations

**1. Exploratory Data Analysis**

![EDA Distributions](eda_distributions.png)

**2. Word Clouds**

![Word Clouds](wordclouds.png)

**3. Model Comparison**

![Model Comparison](model_comparison.png)

**4. Confusion Matrices and ROC Curves**

![Confusion Matrices and ROC Curves](confusion_matrices_and_roc.png)

## Project Structure

```text
Capstone_email_spam_classification/
│
├── email_spam_classification.ipynb
├── emails.csv
├── dataset_loader.py
├── predict_email.py
├── spam_classifier_pipeline.pkl
│
├── confusion_matrices_and_roc.png
├── eda_distributions.png
├── model_comparison.png
├── wordclouds.png
│
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/VinamPal/Capstone_email_spam_classification.git
```

### 2. Navigate to the project directory

```bash
cd Capstone_email_spam_classification
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk joblib wordcloud
```

### 4. Open the Jupyter Notebook

```bash
jupyter notebook email_spam_classification.ipynb
```

Alternatively, upload the notebook to Google Colab and execute its cells after making the dataset available in the working directory.

### 5. Run email predictions

The saved model can be used through the prediction script:

```bash
python predict_email.py "Congratulations! You have won a free gift. Claim now!"
```

Refer to `predict_email.py` for the supported prediction interface.

## Future Improvements

- Train and validate the models using larger, real-world email datasets.
- Improve generalization through more diverse email samples.
- Experiment with additional NLP techniques.
- Evaluate performance on unseen and independently collected emails.
- Develop a web-based interface for real-time email classification.
- Explore advanced machine learning and deep learning approaches.

## Author

**Vinam Pal**

GitHub: [@VinamPal](https://github.com/VinamPal)

## License

No license has currently been specified. Please check dataset redistribution permissions before reusing or distributing the dataset.
