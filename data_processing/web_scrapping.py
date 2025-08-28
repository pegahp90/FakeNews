import pandas as pd
import numpy as np
import re
import json
import asyncio
import aiohttp
from bs4 import BeautifulSoup

async def fetch(session, url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        async with session.get(url, headers=headers, timeout=200) as response:
            response.raise_for_status()
            return await response.text()
    except Exception as e:
        return None

async def extract_article_text(session, url):
    html = await fetch(session, url)
    if html is None:
        return None
    
    soup = BeautifulSoup(html, 'html.parser')
    paragraphs = soup.find_all('p')
    return " ".join([p.get_text() for p in paragraphs]).strip()

async def extract_date(session, url):
    html = await fetch(session, url)
    if html is None:
        return None
    
    soup = BeautifulSoup(html, 'html.parser')

    # Extract from meta tags
    for meta_tag in soup.find_all("meta"):
        if meta_tag.get("property") in ["article:published_time", "og:updated_time"]:
            return meta_tag.get("content")
        if meta_tag.get("name") in ["date", "DC.date.issued", "publish_date"]:
            return meta_tag.get("content")

    # Extract from URL if it contains a date (YYYY/MM/DD format)
    match = re.search(r'(\d{4})/(\d{2})/(\d{2})', url)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"

    return None

async def main(urls):
    async with aiohttp.ClientSession() as session:
        tasks_text = [extract_article_text(session, url) for url in urls]
        tasks_date = [extract_date(session, url) for url in urls]
        
        articles = await asyncio.gather(*tasks_text)
        dates = await asyncio.gather(*tasks_date)

        return articles, dates

def web_scraping(df, real_fake):
    df['news_url'] = df['news_url'].apply(lambda url: url if isinstance(url, float) and np.isnan(url) else ('http://' + url if not url.startswith(('http://', 'https://')) else url))
    articles, dates = asyncio.run(main(df['news_url'].tolist()))

    df['text'] = articles
    df['date'] = dates
    df['number_of_retweets'] = df['tweet_ids'].apply(lambda x: len(set(str(x).split('\t'))) if pd.notna(x) else 0)
    df.drop(columns=['tweet_ids'], inplace=True)
    df['news_type'] = real_fake

    return df

real_df = pd.read_csv("gossipcop_real.csv")#.head(50)
fake_df = pd.read_csv("gossipcop_fake.csv")#.head(50)

print("Read done")
print(f"After reading, fake_df length: {len(fake_df)}")

real_df = real_df[real_df['id'].str.startswith('gossipcop')]
fake_df = fake_df[fake_df['id'].str.startswith('gossipcop')]

real_df = real_df[real_df['news_url'].notna()]
fake_df = fake_df[fake_df['news_url'].notna()]

print(f"Before scraping, fake_df length: {len(fake_df)}")

real_df = web_scraping(real_df, "real")
fake_df = web_scraping(fake_df, "fake")
print("Scrapping done")
print("Fake df len: ", len(fake_df))
print("Null Records: ", len(fake_df[fake_df['text'].isna()]))
print("Null Records: ", len(real_df[real_df['text'].isna()]))

real_df = real_df[~real_df['text'].isna()]
fake_df = fake_df[~fake_df['text'].isna()]

print("Final Records Fake: ", len(fake_df))
print("Final Records Real: ", len(real_df))

print(fake_df.head(3))
real_df.to_parquet("real_scraped.parquet", index=False, compression="gzip")
fake_df.to_parquet("fake_scraped.parquet", index=False, compression="gzip")
