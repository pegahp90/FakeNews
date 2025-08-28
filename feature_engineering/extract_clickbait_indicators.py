#%%
import pandas as pd
import re
import os

CLICKBAIT_KEYWORDS = {"shocking", "unbelievable", "you won’t believe", "this will shock you", "must see", "secret", "top", "amazing", "mind-blowing"}


#%%
def extract_clickbait_features(title):
    if not isinstance(title, str):
        return pd.Series([0, 0, 0, 0, 0], index=[
            'clickbait_exclamation', 'clickbait_question', 'clickbait_length', 'clickbait_keyword', 'clickbait_score'
        ])
    
    title = title.lower()
    
    exclamation_count = title.count("!")
    question_count = title.count("?")
    
    title_length = len(title.split())
    
    keyword_present = any(keyword in title for keyword in CLICKBAIT_KEYWORDS)
    
    clickbait_score = (exclamation_count * 0.3) + (question_count * 0.3) + (keyword_present * 0.4)
    
    return pd.Series([
        exclamation_count, question_count, title_length, int(keyword_present), clickbait_score
    ], index=[
        'clickbait_exclamation', 'clickbait_question', 'clickbait_length', 'clickbait_keyword', 'clickbait_score'
    ])


#%%

def load_snappy_parquet_from_folder(folder_path):
    parquet_files = [os.path.join(folder_path, file) for file in os.listdir(folder_path) if file.endswith('.snappy.parquet')]
    
    if not parquet_files:
        print("No .snappy.parquet files found in the folder.")
        return None
    
    dataframes = [pd.read_parquet(file) for file in parquet_files]
    combined_df = pd.concat(dataframes, ignore_index=True)
    
    print(f"Successfully loaded {len(parquet_files)} .snappy.parquet files into a single df.")
    return combined_df

#%%
folder_path = "Data/Processed/joined_data"
df = load_snappy_parquet_from_folder(folder_path)
#%%
if df is not None and 'title' in df.columns:
    df[['clickbait_exclamation', 'clickbait_question', 'clickbait_length', 'clickbait_keyword', 'clickbait_score']] = df['title'].apply(extract_clickbait_features)

#%%
clickbait_df = df[df['clickbait_keyword'] > 0.0]
print(f"Actual number of rows: {len(df)}")
print(f"News with clickbait indicators: {len(clickbait_df)}")


#%%
#clickbait_df.head()
#%%
output_path = "Data/feature_engineering/clickbait_processed_data.parquet"
df.to_parquet(output_path, index=False)
