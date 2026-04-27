'''
Аналіз тональності відгуків про товари (ІІІ рівень).
'''

import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
from preprocessing import preprocess_pipeline

# Завантаження словника VADER
nltk.download('vader_lexicon', quiet=True)


# Порогові значення класифікації тональності
POSITIVE_THRESHOLD =  0.05
NEGATIVE_THRESHOLD = -0.05


def translate_to_english(text: str) -> str:
    '''
    Перекладає текст на англійську мову через Google Translate API.
    '''
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        return translated if translated else text
    except Exception:
        return text


def analyze_textblob(text: str) -> tuple[float, str]:
    '''
    Визначає тональність тексту за допомогою TextBlob.
    '''
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity

    if polarity > 0.3:
        label = 'Positive'
    elif polarity < -0.3:
        label = 'Negative'
    else:
        label = 'Neutral'

    return round(polarity, 4), label


def analyze_vader(text: str) -> tuple[float, str]:
    '''
    Визначає тональність тексту за допомогою VADER.
    '''
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']

    if compound >= POSITIVE_THRESHOLD:
        label = 'Positive'
    elif compound <= NEGATIVE_THRESHOLD:
        label = 'Negative'
    else:
        label = 'Neutral'

    return round(compound, 4), label


def classify_final(textblob_label: str, vader_label: str) -> str:
    '''
    Визначає фінальну мітку тональності на основі голосування двох методів.
    Якщо обидва методи дають однаковий результат → приймаємо його.
    Якщо розходження → пріоритет надається VADER.
    '''
    if textblob_label == vader_label:
        return textblob_label
    return vader_label


def analyze_review(row: pd.Series) -> pd.Series:
    '''
    Повний конвеєр аналізу одного відгуку.
    Застосовує: переклад → очищення → TextBlob → VADER → фінальна мітка.
    '''
    text = str(row['review'])

    # Переклад на англійську
    text_en = translate_to_english(text)

    # Попередня обробка (очищення + лематизація)
    preprocessed = preprocess_pipeline(text_en)
    if not preprocessed.strip():
        preprocessed = text_en

    # TextBlob
    tb_polarity, tb_label = analyze_textblob(preprocessed)

    # VADER
    va_compound, va_label = analyze_vader(preprocessed)

    # Фінальна мітка
    final_label = classify_final(tb_label, va_label)

    return pd.Series({
        'preprocessed_text': preprocessed,
        'textblob_polarity':  tb_polarity,
        'textblob_label':     tb_label,
        'vader_compound':     va_compound,
        'vader_label':        va_label,
        'sentiment_label':    final_label
    })


def run_sentiment_analysis(reviews_df: pd.DataFrame,
                            output_dir: str = 'results') -> pd.DataFrame:
    '''
    Головна функція аналізу тональності (ІІІ рівень складності).
    Застосовує конвеєр аналізу до кожного відгуку у DataFrame.
    Зберігає результати у CSV та будує кругові діаграми.
    '''
    print('\n' + '='*60)
    print('  Рівень ІІІ: Аналіз тональності відгуків')
    print('='*60)
    print(f'\n  Всього відгуків: {len(reviews_df)}')

    # Застосовуємо конвеєр до кожного рядка
    result_cols = reviews_df.apply(analyze_review, axis=1)
    result_df = pd.concat([reviews_df.reset_index(drop=True), result_cols], axis=1)

    # Виведення детальних результатів
    print('  Детальні результати:')
    print('-' * 70)
    for _, row in result_df.iterrows():
        print(f"  Товар:    {row['product']}")
        print(f"  Відгук:   {row['review'][:80]}...")
        print(f"  TextBlob: polarity={row['textblob_polarity']:.4f} → {row['textblob_label']}")
        print(f"  VADER:    compound={row['vader_compound']:.4f}  → {row['vader_label']}")
        print(f"  Результат: [{row['sentiment_label']}]")
        print('-' * 70)

    # Зведена статистика
    print('\n  Зведена статистика тональності:')
    counts = result_df['sentiment_label'].value_counts()
    for label, count in counts.items():
        pct = count / len(result_df) * 100
        print(f'    {label}: {count} ({pct:.1f}%)')

    # Збереження результатів
    os.makedirs(output_dir, exist_ok=True)

    # Зберігаємо повні результати
    full_path = os.path.join(output_dir, 'my_processed_csv_file.csv')
    result_df.to_csv(full_path, index=False, encoding='utf-8-sig')
    print(f'\n  Результати аналізу збережені: {full_path}')

    short_df = result_df[['review', 'preprocessed_text', 'sentiment_label']]
    reviews_path = os.path.join(output_dir, 'reviews.csv')
    reviews_df.to_csv(reviews_path, index=False, encoding='utf-8-sig')
    print(f'  Відгуки збережені: {reviews_path}')

    plot_sentiment_pie(result_df, output_dir)

    return result_df


def plot_sentiment_pie(df: pd.DataFrame, output_dir: str = 'results') -> None:
    '''
    Будує кругову діаграму розподілу тональностей відгуків.
    '''
    colors_map = {
        'Positive': '#4CAF50',
        'Neutral':  '#FFC107',
        'Negative': '#F44336'
    }

    counts = df['sentiment_label'].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [colors_map.get(l, '#9E9E9E') for l in labels]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(
        values,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        wedgeprops={'linewidth': 0.5, 'edgecolor': 'white'}
    )
    ax.set_title('Розподіл тональності відгуків (Epicentrk)', fontsize=13, pad=14)
    plt.tight_layout()

    path = os.path.join(output_dir, 'sentiment_pie.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Діаграма тональності збережена: {path}')