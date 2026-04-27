'''
Лабораторна робота №5
Дисципліна: Аналіз та обробка природної мови (NLP)
Тема: Аналіз подібності та визначення тональності текстових повідомлень
Рівень складності: І, ІІ та ІІІ
Варіант: 5
Виконав: Омельченко Богдан


Використані бібліотеки:
Package             Version
------------------- -------
requests            2.33.1
beautifulsoup4      4.14.3
lxml                6.1.0
nltk                3.9.4
spacy               3.8.13
matplotlib          3.10.9
scikit-learn        1.8.0
pandas              3.0.2
numpy               2.4.4
textblob            0.20.0
vaderSentiment      3.3.2
deep-translator     1.11.4
seaborn             0.13.1


Структура проекту:
  main.py          - головний файл
  scraper.py       - web-скрапінг трьох платформ (І рівень)
  preprocessing.py - конвеєр попередньої обробки тексту (І рівень)
  similarity.py    - порівняльний аналіз між платформами (ІІ рівень)
  sentiment.py     - аналіз тональності відгуків (ІІІ рівень)
  results/         - директорія для збереження вихідних файлів
'''

import os
from scraper      import scrape_all_categories, scrape_all_reviews, save_to_files
from similarity   import run_similarity_analysis
from sentiment    import run_sentiment_analysis

OUTPUT_DIR = 'results'


def print_header(text: str) -> None:
    '''
    Форматований виведення заголовку етапу виконання.
    '''
    line = '=' * 60
    print(f'\n{line}')
    print(f'  {text}')
    print(f'{line}')


def main() -> None:
    '''
    Головна функція програми.
    Виконує три рівні складності лабораторної роботи послідовно.
    '''
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('\n' + '='*60)
    print('  Лабораторна робота №5')
    print('  Аналіз подібності та визначення тональності текстових повідомлень')
    print('  Платформи: Epicentrk, Hotline, Prom')
    print('='*60)


    # Рівень І: Web-скрапінг та агрегація даних
    print_header('Рівень І: Web-скрапінг платформ')
    print('  Платформи: Epicentrk, Hotline, Prom')
    print('  Категорії: Ноутбуки, Телевізори, Холодильники')

    # Збираємо товари з трьох платформ для трьох категорій
    all_data = scrape_all_categories()

    # Зберігаємо результати у CSV-файли
    print('\n  Зберігаємо результати:')
    save_to_files(all_data, OUTPUT_DIR)

    # Виводимо зведену таблицю по кожній категорії
    for category, df in all_data.items():
        print(f'\nКатегорія: {category.upper()}')
        print(df.to_string(index=False))

    # Рівень ІІ: Порівняльний аналіз між платформами
    run_similarity_analysis(all_data, OUTPUT_DIR)

    # Рівень ІІІ: Аналіз тональності відгуків
    print_header('Рівень ІІІ: Збираємо відгуки про товари')
    reviews_df = scrape_all_reviews(all_data)
    print(reviews_df[['product', 'platform']].to_string(index=False))

    # Запускаємо аналіз тональності
    result_df = run_sentiment_analysis(reviews_df, OUTPUT_DIR)


    # Завершення
    print('\n' + '='*60)
    print('  Програму виконано успішно!')
    print('='*60)

    # Перелік створених файлів
    print('\n  Збережені файли:')
    for f in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, f)
        print(f'    {f}')


if __name__ == '__main__':
    main()