# Email/SMS Spam Classifier using NLP

An AI project that classifies Email/SMS messages as either "spam" or "ham" (not spam) using Natural Language Processing (NLP) techniques and a Random Forest classifier.

## 📋 Project Overview

Spam messages are a significant nuisance. This project tackles the problem by building a robust text classification model. The process involves cleaning and preprocessing text data, engineering relevant features, vectorizing the text using TF-IDF, and training a supervised learning model to achieve high accuracy in distinguishing spam from legitimate messages.

## 📊 Dataset

The model is trained on the **SMS Spam Collection Dataset** (`SMSSpamCollection.csv`), a public dataset of 5,568 SMS messages labeled as either `ham` or `spam`.

- **Number of instances:** 5,568
- **Number of ham (legitimate) messages:** 4,822 (86.6%)
- **Number of spam messages:** 746 (13.4%)
- **Features:** `label` (Target), `body_text` (Raw SMS content)

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Libraries:**
  - **Data Handling & Analysis:** `pandas`, `numpy`
  - **Visualization:** `matplotlib`, `seaborn`
  - **Natural Language Processing (NLP):** `nltk` (stopwords, tokenization, PorterStemmer)
  - **Machine Learning:** `scikit-learn` (TF-IDF, RandomForest, Model Evaluation)

## 🚀 Methodology & Workflow

### 1. Data Loading and Exploration
- Loaded the dataset and assigned appropriate column names (`label`, `body_text`).
- Performed exploratory data analysis (EDA) to understand class distribution, data types, and check for missing values.

### 2. Text Preprocessing
A crucial step to clean and standardize the raw text data. The `clean_text` function performs the following:
- **Remove Punctuation:** All punctuation marks are stripped from the text.
- **Tokenization:** Sentences are split into individual words (tokens).
- **Remove Stopwords:** Common English words (e.g., "the", "is", "and") are filtered out.
- **Stemming:** Words are reduced to their root form (e.g., "running" → "run") using the Porter Stemmer.

### 3. Feature Engineering
To provide the model with more signals, three new features were created from the raw text:
- **`body_len`:** The length of the message.
- **`punct%`:** The percentage of characters that are punctuations.
- **`cap%`:** The percentage of characters that are capitalized.

### 4. Text Vectorization (TF-IDF)
- Text data cannot be used directly by ML models. The cleaned text was converted into a numerical format using **Term Frequency-Inverse Document Frequency (TF-IDF)**.
- **Bigrams** (`ngram_range=(2,2)`) were used to capture pairs of words, which can better help in understanding context (e.g., "check this" vs. "this check").

### 5. Model Building & Training
- **Algorithm:** **Random Forest Classifier**.
- **Training:** The dataset was split into 75% for training and 25% for testing.
- To ensure the model's robustness and avoid overfitting, I also performed **k-fold cross-validation** (with k=3), which confirmed the stability of the results across different data splits.
- The model was trained on the combined feature set (engineered features + TF-IDF vectors).


### 6. Model Evaluation
The model's performance was evaluated on the unseen test data, yielding the following results:
- **Accuracy:** **94.9%**
- **Confusion Matrix:**
  | | Predicted: Ham | Predicted: Spam |
  | :--- | :---: | :---: |
  | **Actual: Ham** | 1197 (TN) | 0 (FP) |
  | **Actual: Spam** | 71 (FN) | 124 (TP) |
- **Precision:** 1 (When the model says "spam", it is correct 100% of the time).
- **Recall:** 0.636.

## 📁 Repository Structure

```
Email-Spam-Filter/
│
├── Email_spam_filtering.ipynb  # Main Jupyter Notebook with full code
├── SMSSpamCollection.csv       # Dataset (please download from source*)
└── README.md                   # This file
```
*_Note: The original dataset is widely available. You can find it on platforms like [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) or the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)._

## 🔮 Future Improvements

- Experiment with other vectorization techniques (e.g., Word2Vec, GloVe).
- Try different classification algorithms (e.g., SVM, XGBoost, Naive Bayes) and compare performance.
- Deploy the model as a simple web application using Flask or Streamlit.
- Implement more advanced text preprocessing (e.g., Lemmatization instead of Stemming).

## 👩‍💻 Author

**Eya Zaoui**
- 💼 AI & Software Engineer | Passionate about Machine Learning, Expert Systems, and Optimization Algorithms
- 📧 Email: zaouieya2@gmail.com
- 🔗 LinkedIn: [linkedin.com/in/eya-zaoui](linkedin.com/in/eya-zaoui)

## 🙏 Acknowledgments

- The dataset was sourced from the UCI Machine Learning Repository.
- Thanks to the open-source community for the invaluable Python libraries used in this project.
