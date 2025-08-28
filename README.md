# CMPT733fakenews

## Project Structure

The goal of this project is to build a robust data pipeline for fake news detection using the following steps:
1.  Web Scraping
2.  Data Cleaning
3.  Feature Engineering for Machine Learning
4.  Building Maching Learning Models


## Dataset Used

1. [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) 


## Code Overview

#### Data Extraction & Preprocessing
- HTML Parsing via BeautifulSoup
- Extracted key fields: Title, Text, Date, Source
- Cleaning steps:
	-	Removed HTML, special characters, non-English text, duplicates
	-	Normalized casing, punctuation, and dates
	-	Lemmatization applied
 
#### Feature Engineering
- Clickbait Indicators: Listicle words, punctuation, exaggerated claims
- Readability Scores: Flesch Reading Ease, Gunning Fog, SMOG, etc.
- Sentiment Analysis: Subjectivity and polarity scoring

#### Modeling
- Models trained using combined and enriched datasets: Logistic Regression, Random Forest, Decision Tree, XGBoost, LSTM
- Evaluation: Accuracy,Recall, Precision, F1-score


## Steps to Run

#### 1. Install the following dependencies

- pip install pandas
- pip install numpy
- pip install beautifulsoup4
- pip install requests
- pip install nltk
- pip install textstat
- pip install scikit-learn
- pip install matplotlib
- pip install seaborn
- pip install vaderSentiment
- pip install xgboost
- pip install joblib

 If you’re using Google Colab, you can install these packages directly in a code cell 
 
 
#### 2. Run the files under data_processing/ to get the preprocessed data

- python data_processing/process_fakenewsdata.py
- python data_processing/web_scrapping.py
- python data_processing/preprocessing.py


#### 3. Run the files under feature_engineering/ to get the final data used for training the ml models

- python feature_engineering/extract_clickbait_indicators.py
- python feature_engineering/extract_readability_scores.py
- python feature_engineering/sent_analysis.py


#### 4. Run the cells in modeling/models.ipynb 
This file has all the models we tried and finalized for the predictions


#### 5. Run the cells in testing/api_testing.ipynb 
This is to predict the real-time news data using the https://newsapi.org/

  
