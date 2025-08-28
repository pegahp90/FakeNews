#%%
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', force=True)
nltk.download('stopwords', force=True)
nltk.download('wordnet', force=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


#%%
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = word_tokenize(text)
    
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return ' '.join(words)
#%%
def preprocess_dataframe(df):
    # Clean only 'title' and 'text' columns, replacing them with cleaned versions
    cleaned_data = {}
    for col in ['title', 'text']:
        if col in df.columns:
            cleaned_data[f'cleaned_{col}'] = df[col].astype(str).apply(clean_text)
    
    return pd.DataFrame(cleaned_data)
#%%
def preprocess_dataframe(df):
    # Rename 'id' column to 'news_id'
    if 'id' in df.columns:
        df.rename(columns={'id': 'news_id'}, inplace=True)
    
    # Create cleaned versions of 'title' and 'text' columns
    for col in ['title', 'text']:
        if col in df.columns:
            df[f'cleaned_{col}'] = df[col].astype(str).apply(clean_text)
    
    # Drop original 'title' and 'text' columns
    df = df.drop(columns=['title', 'text'], errors='ignore')
    
    # Add new unique 'id' column for easier joins
    df.insert(0, 'id', range(1, len(df) + 1))
    
    return df
#%%
file_paths = {
    "fake_scrapped": "Data/Processed/fake_scrapped.parquet",
    "real_scrapped": "Data/Processed/real_scrapped.parquet"
}

dfs = [pd.read_parquet(path) for path in file_paths.values()]
combined_df = pd.concat(dfs, ignore_index=True)


#%%
combined_df = preprocess_dataframe(combined_df)


#%%
#combined_df.head()
#%%
output_path = "Data/Processed/processed_scraped_newsdata.parquet"
combined_df.to_parquet(output_path, index=False)
