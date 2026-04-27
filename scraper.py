'''
Web-скрапінг трьох платформ продажу побутової техніки.
Платформи: Epicentrk, Hotline, Prom
Категорії: ноутбуки (computers), телевізори (tvs), холодильники (fridges)
Пагінація: до 5 сторінок на кожну категорію кожного сайту
'''

import re
import time
import os
import requests
from bs4 import BeautifulSoup
import pandas as pd


# Заголовок HTTP-запиту для імітації звернення браузера
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/146.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'uk-UA,uk;q=0.9,en;q=0.8',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
}


# URL-адреси першої сторінки кожної категорії на кожній платформі
BASE_URLS = {
    'computers': {
        'epicentrk': 'https://epicentrk.ua/ua/shop/noutbuki/',
        'hotline':   'https://hotline.ua/ua/computer/noutbuki-netbuki/',
        'prom':      'https://prom.ua/ua/Noutbuki',
    },
    'tvs': {
        'epicentrk': 'https://epicentrk.ua/ua/shop/televizory/',
        'hotline':   'https://hotline.ua/ua/av/televizory/',
        'prom':      'https://prom.ua/ua/Televizory',
    },
    'fridges': {
        'epicentrk': 'https://epicentrk.ua/ua/shop/kholodilniki/',
        'hotline':   'https://hotline.ua/ua/bt/holodilniki/',
        'prom':      'https://prom.ua/ua/Holodilniki',
    },
}

# Кількість сторінок пагінації для парсингу
MAX_PAGES = 5


def get_soup(url: str) -> BeautifulSoup | None:
    '''
    Здійснює HTTP-запит та повертає об'єкт BeautifulSoup.
    '''
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
        return BeautifulSoup(response.text, 'lxml')
    except requests.exceptions.RequestException as e:
        print(f'    Помилка запиту ({url}): {e}')
        return None


def build_page_url(platform: str, base_url: str, page: int) -> str:
    '''
    Формує URL конкретної сторінки пагінації для кожної платформи.
    Сторінка 1 завжди повертає базовий URL без параметрів.
    '''
    if page == 1:
        return base_url
    if platform == 'epicentrk':
        return base_url + f'?PAGEN_1={page}'
    if platform == 'hotline':
        return base_url + f'?p={page}'
    if platform == 'prom':
        return base_url + f';{page}'
    return base_url



# Парсери сторінок
def parse_epicentrk_page(soup: BeautifulSoup) -> list[dict]:
    '''
    Парсить одну сторінку Epicentrk.ua.
    '''
    cards = soup.find_all('li', attrs={'data-test-small-card': True})
    items = []
    for card in cards:
        name_p = card.find('p', attrs={'data-product-card-name': True})
        if not name_p:
            continue
        a_tag = name_p.find('a')
        name = (a_tag.get('title') or a_tag.get_text(strip=True)) if a_tag else name_p.get_text(strip=True)

        price_div = card.find('div', attrs={'data-product-price-main': True})
        if price_div:
            raw   = price_div.get('title', '')
            price = re.sub(r'[^\d]', '', raw)
        else:
            price = 'N/A'

        items.append({'name': name, 'price': price})
    return items


def parse_hotline_page(soup: BeautifulSoup) -> list[dict]:
    '''
    Парсить одну сторінку Hotline.ua.
    '''
    cards = soup.find_all(
        'div',
        class_=lambda c: c and 'list-item' in c and 'list-item--row' in c
    )
    items = []
    for card in cards:
        name_tag = card.find('a', class_=lambda c: c and 'item-title' in c)
        name = name_tag.get_text(strip=True) if name_tag else None
        if not name:
            continue

        price_div = card.find(
            'div',
            class_=lambda c: c and 'list-item__value-price' in c
        )
        price = 'N/A'
        if price_div:
            raw     = price_div.get_text(separator=' ', strip=True).replace('\xa0', ' ')
            numbers = re.findall(r'\d+', raw)
            if len(numbers) >= 2:
                price = numbers[0] + numbers[1]
            elif numbers:
                price = numbers[0]

        items.append({'name': name, 'price': price})
    return items


def parse_prom_page(soup: BeautifulSoup) -> list[dict]:
    '''
    Парсить одну сторінку Prom.ua.
    '''
    cards = soup.find_all('div', attrs={'data-qaid': 'product_block'})
    items = []
    for card in cards:
        link_tag = card.find('a', attrs={'data-qaid': 'product_link'})
        if link_tag and link_tag.get('title'):
            name = link_tag['title'].strip()
        else:
            name_tag = card.find('span', attrs={'data-qaid': 'product_name'})
            name = name_tag.get_text(strip=True) if name_tag else None
        if not name:
            continue

        price_div = card.find('div', attrs={'data-qaid': 'product_price'})
        if price_div and price_div.get('data-qaprice'):
            price = price_div['data-qaprice']
        elif price_div:
            raw   = price_div.get_text(strip=True).replace('\xa0', '')
            price = re.sub(r'[^\d]', '', raw)
        else:
            price = 'N/A'

        items.append({'name': name, 'price': price})
    return items


# Скрапінг сторінок з пагінацією
def scrape_with_pagination(platform: str, base_url: str,
                            parser_fn) -> list[dict]:
    '''
    Проходить по MAX_PAGES сторінках пагінації та збирає всі товари.
    '''
    all_items = []

    for page in range(1, MAX_PAGES + 1):
        url  = build_page_url(platform, base_url, page)
        soup = get_soup(url)
        if not soup:
            print(f'    Сторінка {page} недоступна, зупиняємо пагінацію.')
            break

        items = parser_fn(soup)
        if not items:
            print(f'    Сторінка {page} порожня, зупиняємо пагінацію.')
            break

        all_items.extend(items)
        print(f'    Стор. {page}: {len(items)} товарів (всього: {len(all_items)})')
        time.sleep(3)

    return all_items


# Парсинг відгуків
def get_epicentrk_product_links(category: str, limit: int = 4) -> list[tuple[str, str]]:
    '''
    Повертає список (назва товару, URL сторінки товару) з Epicentrk для заданої категорії.
    '''
    base_url = BASE_URLS[category]['epicentrk']
    soup     = get_soup(base_url)
    if not soup:
        return []

    links = []
    cards = soup.find_all('li', attrs={'data-test-small-card': True})
    for card in cards[:limit]:
        name_p = card.find('p', attrs={'data-product-card-name': True})
        if not name_p:
            continue
        a_tag = name_p.find('a')
        if not a_tag:
            continue
        name = a_tag.get('title') or a_tag.get_text(strip=True)
        href = a_tag.get('href', '')
        if href.startswith('/'):
            href = 'https://epicentrk.ua' + href
        if href:
            links.append((name, href))

    return links


def scrape_reviews_from_product(product_url: str,
                                 product_name: str,
                                 platform: str) -> list[dict]:
    '''
    Збирає відгуки зі сторінки коментарів товару на Epicentrk.ua.
    '''
    base = product_url.rstrip('/')
    if base.endswith('.html'):
        base = base[:-5]
    comments_url = base + '/comments/'

    soup = get_soup(comments_url)
    if not soup:
        return []

    reviews = []
    review_tags = soup.find_all(
        'p',
        attrs={'data-review-message': True, 'itemprop': 'reviewBody'}
    )

    for tag in review_tags:
        text = tag.get_text(strip=True)
        if len(text) > 10 and 'зауважень нема' not in text.lower():
            reviews.append({
                'product':  product_name,
                'platform': platform,
                'review':   text
            })

    return reviews


def scrape_all_reviews(all_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    '''
    Збирає відгуки про товари зі сторінок /comments/ Epicentrk.ua.
    Обходить перші 5 товарів з кожної з 3 категорій.
    '''
    print('\nЗбираємо відгуки (Epicentrk):')
    all_reviews = []

    for category in ['computers', 'tvs', 'fridges']:
        print(f'  Категорія: {category}')
        links = get_epicentrk_product_links(category, limit=5)

        for name, product_url in links:
            print(f'    {name[:60]}')
            time.sleep(5)
            revs = scrape_reviews_from_product(product_url, name, 'epicentrk')
            if revs:
                all_reviews.extend(revs)
                print(f'    {len(revs)} відгуків')
            else:
                print(f'    Відгуків не знайдено')

    if not all_reviews:
        raise RuntimeError(
            'Не вдалося зібрати відгуки'
        )

    print(f'\n  Всього зібрано відгуків: {len(all_reviews)}')
    return pd.DataFrame(all_reviews)


# Головна функція скрапінгу
PARSERS = {
    'epicentrk': parse_epicentrk_page,
    'hotline':   parse_hotline_page,
    'prom':      parse_prom_page,
}


def scrape_all_categories() -> dict[str, pd.DataFrame]:
    '''
    Збирає товари з усіх трьох платформ для кожної категорії.
    Використовує пагінацію (до MAX_PAGES сторінок).
    '''
    results = {}

    for category in BASE_URLS:
        print(f'\nКатегорія: {category.upper()}')
        rows = []

        for platform, base_url in BASE_URLS[category].items():
            print(f'  Скрапінг {platform}:')
            items = scrape_with_pagination(platform, base_url, PARSERS[platform])

            if not items:
                print(f'  {platform}: товарів не знайдено.')
            else:
                print(f'  {platform}: {len(items)} товарів')

            for item in items:
                rows.append({
                    'platform': platform,
                    'category': category,
                    'name':     item['name'],
                    'price':    item['price'],
                })

        results[category] = pd.DataFrame(rows)

    return results


def save_to_files(data: dict[str, pd.DataFrame],
                  output_dir: str = 'results') -> None:
    '''
    Зберігає результати скрапінгу у CSV-файли окремо для кожної категорії.
    '''
    os.makedirs(output_dir, exist_ok=True)
    filename_map = {
        'computers': 'computers.csv',
        'tvs':       'tvs.csv',
        'fridges':   'fridges.csv',
    }
    for category, df in data.items():
        path = os.path.join(output_dir, filename_map[category])
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'  Збережено: {path}')