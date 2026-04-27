'''
Порівняльний аналіз товарних пропозицій між платформами (ІІ рівень).
'''

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PLATFORMS = ['epicentrk', 'hotline', 'prom']


def build_platform_corpus(df: pd.DataFrame) -> dict[str, str]:
    '''
    Формує зведений текстовий корпус для кожної платформи.
    Використовує сирі назви товарів (колонка "name").
    '''
    corpus = {}
    for platform in PLATFORMS:
        subset = df[df['platform'] == platform]['name']
        if len(subset) > 0:
            corpus[platform] = ' '.join(subset.tolist())
        else:
            corpus[platform] = ''
    return corpus


def compute_similarity(corpus: dict[str, str]) -> pd.DataFrame:
    '''
    Обчислює матрицю косинусної подібності між платформами.
    '''
    texts = [corpus[p] for p in PLATFORMS]

    vectorizer = TfidfVectorizer(
        token_pattern=r'(?u)\b\w+\b',
        min_df=1,
        max_df=0.95,
        max_features=1000
    )
    matrix = vectorizer.fit_transform(texts)

    sim_matrix = cosine_similarity(matrix)

    return pd.DataFrame(sim_matrix, index=PLATFORMS, columns=PLATFORMS)


def analyze_coverage(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Аналізує покриття категорій товарів по платформах.
    '''
    avail = [p for p in PLATFORMS if p in df['platform'].unique()]
    coverage = df.groupby(['platform', 'category']).size().reset_index(name='count')
    pivot = coverage.pivot(index='platform', columns='category', values='count').fillna(0)
    return pivot


def plot_heatmap(sim_df: pd.DataFrame, output_dir: str = 'results') -> None:
    '''
    Будує теплову карту матриці косинусної подібності між платформами.
    '''
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        sim_df,
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',
        vmin=0, vmax=1,
        linewidths=0.5,
        linecolor='white',
        square=True
    )
    plt.title('Косинусна подібність товарних пропозицій між платформами', pad=14)
    plt.tight_layout()

    path = os.path.join(output_dir, 'similarity_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Heatmap збережено: {path}')


def plot_coverage(pivot: pd.DataFrame, output_dir: str = 'results') -> None:
    '''
    Будує стовпчасту діаграму покриття категорій по платформах.
    '''
    pivot.plot(
        kind='bar',
        figsize=(8, 5),
        colormap='Set2',
        edgecolor='white',
        linewidth=0.5
    )
    plt.title('Кількість товарів за категоріями на кожній платформі', pad=12)
    plt.xlabel('Платформа')
    plt.ylabel('Кількість товарів')
    plt.xticks(rotation=0)
    plt.legend(title='Категорія')
    plt.tight_layout()

    path = os.path.join(output_dir, 'products_chart.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Діаграма покриття збережена: {path}')


def run_similarity_analysis(all_data: dict[str, pd.DataFrame],
                             output_dir: str = 'results') -> None:
    '''
    Головна функція порівняльного аналізу (ІІ рівень складності).
    '''
    print('\n' + '='*60)
    print('  Рівень ІІ: Порівняльний аналіз між платформами')
    print('='*60)

    combined_df = pd.concat(all_data.values(), ignore_index=True)

    # Покриття категорій
    print('\n  Аналіз покриття категорій:')
    coverage = analyze_coverage(combined_df)
    print(coverage.to_string())

    # Косинусна подібність
    print('\n  Матриця косинусної подібності (TF-IDF):')
    corpus = build_platform_corpus(combined_df)
    sim_df = compute_similarity(corpus)
    print(sim_df.round(4).to_string())

    # Збереження матриці
    os.makedirs(output_dir, exist_ok=True)
    sim_path = os.path.join(output_dir, 'similarity_results.csv')
    sim_df.to_csv(sim_path, encoding='utf-8-sig')
    print(f'\n  Матриця подібності збережена: {sim_path}')

    # Інтерпретація
    print('\n  Інтерпретація:')
    for i in range(len(PLATFORMS)):
        for j in range(i + 1, len(PLATFORMS)):
            p1, p2 = PLATFORMS[i], PLATFORMS[j]
            score  = sim_df.loc[p1, p2]
            level  = (
                'висока подібність асортименту'  if score > 0.6 else
                'середня подібність асортименту' if score > 0.3 else
                'низька подібність асортименту'
            )
            print(f'    {p1} <-> {p2}: {score:.4f} -> {level}')

    plot_heatmap(sim_df, output_dir)
    plot_coverage(coverage, output_dir)