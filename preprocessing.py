'''
Конвеєр попередньої обробки тексту.
Етапи: фільтрація → нормалізація → токенізація → видалення стоп-слів → лематизація → TF-IDF векторизація
'''

import re
import spacy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    nlp = spacy.load('en_core_web_sm')
except OSError:
    import spacy.cli
    spacy.cli.download('en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')


def clean_text(text: str) -> str:
    '''
    Фільтрація та нормалізація тексту.
    Видаляє цифри, розділові знаки, зайві пробіли.
    Приводить текст до нижнього регістру.
    '''
    # Видалення цифр та одиниць виміру
    text = re.sub(r'\d+["\']*\w*', '', text)
    # Видалення спеціальних символів, залишаємо лише літери та пробіли
    text = re.sub(r'[^a-zA-Zа-яА-ЯіІїЇєЄ\s]', ' ', text)
    # Видалення зайвих пробілів
    text = re.sub(r'\s+', ' ', text).strip()
    # Нормалізація до нижнього регістру
    text = text.lower()
    return text


def tokenize_and_filter(text: str) -> list[str]:
    '''
    Токенізація та видалення стоп-слів.
    '''
    doc = nlp(text)
    # Відфільтровуємо стоп-слова та нелітерні токени
    tokens = [
        token.text for token in doc
        if not token.is_stop and token.is_alpha and len(token.text) > 1
    ]
    return tokens


def lemmatize(tokens: list[str]) -> list[str]:
    '''
    Лематизація: зводить кожен токен до словникової форми.
    '''
    doc = nlp(' '.join(tokens))
    lemmas = [
        token.lemma_ for token in doc
        if not token.is_stop and token.is_alpha and len(token.lemma_) > 1
    ]
    return lemmas


def preprocess_pipeline(text: str) -> str:
    '''
    Повний конвеєр попередньої обробки тексту.
    Виконує послідовно: clean → tokenize → lemmatize.
    '''
    cleaned = clean_text(text)
    tokens  = tokenize_and_filter(cleaned)
    lemmas  = lemmatize(tokens)
    return ' '.join(lemmas)


def vectorize_tfidf(corpus: list[str]) -> tuple:
    '''
    TF-IDF векторизація корпусу текстів.
    '''
    vectorizer = TfidfVectorizer(
        max_df=0.85,     # ігноруємо терміни, що зустрічаються у >85% документів
        min_df=1,        # мінімальна кількість документів, де термін присутній
        max_features=500 # обмеження словника для ефективності
    )
    matrix = vectorizer.fit_transform(corpus)
    return matrix, vectorizer


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Застосовує повний конвеєр обробки до колонки "name" у DataFrame.
    Додає колонку "preprocessed_text" з результатом обробки.
    '''
    df = df.copy()
    df['preprocessed_text'] = df['name'].apply(preprocess_pipeline)
    return df