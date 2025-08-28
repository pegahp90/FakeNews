# %%
import numpy as np
import pandas as pd
import re
import nltk
import spacy

nltk.download('stopwords')
nltk.download('punkt')
nlp = spacy.load("en_core_web_sm")

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from IPython.display import display

# %%
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')

# %%
print(true_df.info())
true_df.head(5)

# %%
print(true_df['subject'].value_counts())
true_df.describe()

# %%
true_df['subject'].value_counts()

# %%
print(fake_df.info())
fake_df.head(5)

# %%
print(fake_df['subject'].value_counts())
fake_df.describe()

# %%
fake_df['subject'].value_counts()

# %%
true_df['category'] = 'real'
true_df.head(5)

# %%
fake_df['category'] = 'fake'
fake_df.head(5)

# %%
df = pd.concat([fake_df,true_df],ignore_index=True)
df.describe()

# %%
df = df.sample(frac=1,random_state=42).reset_index(drop=True)
df.head(5)

# %%
df['id']=range(1,len(df)+1)
df.head(5)

# %%
df.info()  
#no missing value
#21417 real (2 subjects: politics news, world news)
#23481 fake (6 subjects: News, politics, left-news, Government News, US_News, Middle-east)        778

# %%
print(df['text'])

# %%
import re
import pandas as pd
import spacy
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

contractions_dict = {
    r"can't": "can not", r"won't": "will not", r"I'm": "I am", r"I've": "I have",
    r"I'd": "I would", r"I'll": "I will", r"you're": "you are", r"you've": "you have",
    r"you'd": "you would", r"you'll": "you will", r"he's": "he is", r"he'll": "he will",
    r"she's": "she is", r"she'll": "she will", r"it's": "it is", r"it'll": "it will",
    r"they're": "they are", r"they've": "they have", r"they'll": "they will", 
    r"we're": "we are", r"we've": "we have", r"we'll": "we will", r"isn't": "is not",
    r"aren't": "are not", r"wasn't": "was not", r"weren't": "were not", r"don't": "do not",
    r"doesn't": "does not", r"didn't": "did not", r"hasn't": "has not", r"haven't": "have not",
    r"hadn't": "had not", r"couldn't": "could not", r"shouldn't": "should not",
    r"mightn't": "might not", r"mustn't": "must not", r"needn't": "need not"
}
contractions_re = re.compile(r'\b(' + '|'.join(contractions_dict.keys()) + r')\b')

negation_words = {'not', "n't", 'no', 'never', 'none', 'nothing', 'nowhere', "do", "does"}
stop_words = set(stopwords.words('english')) - negation_words  # Keep negation words

tokenizer = RegexpTokenizer(r'\w+')

def expand_contractions(text):
    return contractions_re.sub(lambda match: contractions_dict[match.group(0)], text)

def preprocess_text(text): 
    text = text.lower().strip()
    text = expand_contractions(text)
    
    text = re.sub(r'\bU\.?\s?S\.?\b', 'united_states', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(\d+)(st|nd|rd|th)\b', r'\1', text)  # Remove ordinal suffixes
    text = re.sub(r'[^\w\s-]', '', text)  # Remove punctuation, keep hyphens
    text = re.sub(r'\d+', '', text)  # Remove numbers

    words = tokenizer.tokenize(text) 
    variant_map = {"realdonaldtrump": "trump"}
    words = [variant_map.get(w, w) for w in words]
    words = [word for word in words if word not in stop_words]  # Stopword removal
    
    return " ".join(words)

def lemmatize_text(texts):
    """Batch process texts with lemmatization using nlp.pipe()"""
    lemmatized_texts = []
    for doc in nlp.pipe(texts, batch_size=1000, n_process=4): 
        lemmatized_texts.append(" ".join([token.lemma_ for token in doc]))
    return lemmatized_texts

if __name__ == '__main__':
    # Processing the DataFrame
    df1 = df.copy()
    df1.drop(columns=['date'], inplace=True)

    df1['processed_text'] = df1['text'].apply(preprocess_text)
    df1['processed_title'] = df1['title'].apply(preprocess_text)

    # Process lemmatization in chunks
    chunk_size = 1000
    num_chunks = len(df1) // chunk_size + 1

    lemmatized_texts, lemmatized_titles = [], []
    for i in range(num_chunks):
        text_chunk = df1['processed_text'].iloc[i * chunk_size: (i + 1) * chunk_size].tolist()
        title_chunk = df1['processed_title'].iloc[i * chunk_size: (i + 1) * chunk_size].tolist()

        lemmatized_texts.extend(lemmatize_text(text_chunk))  # Process only a chunk at a time
        lemmatized_titles.extend(lemmatize_text(title_chunk))

    df1['lemmatized_text'] = lemmatized_texts
    df1['lemmatized_title'] = lemmatized_titles
    df1.drop(columns=['processed_text', 'processed_title', 'text', 'title'], inplace=True)

    print(df1.head(3))
    df1.to_parquet("processed_data.parquet", index=False, compression="gzip")



# %%
