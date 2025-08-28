#%%
import pandas as pd
import textstat
import os

def compute_readability_scores(text):
    if not isinstance(text, str) or text.strip() == "":
        return pd.Series([0, 0, 0], index=['flesch_reading_ease', 'gunning_fog', 'automated_readability_index'])
    
    flesch_score = textstat.flesch_reading_ease(text)
    gunning_fog = textstat.gunning_fog(text)
    ari = textstat.automated_readability_index(text)
    
    return pd.Series([flesch_score, gunning_fog, ari], index=['flesch_reading_ease', 'gunning_fog', 'automated_readability_index'])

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
#df.head()
#%%
if df is not None and 'text' in df.columns:
    df[['flesch_reading_ease', 'gunning_fog', 'automated_readability_index']] = df['text'].apply(compute_readability_scores)
    
    #df.head()

    output_path = "Data/feature_engineering/readability_processed_data.parquet"
    df.to_parquet(output_path, index=False)
