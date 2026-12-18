import html
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'steam_games.csv'

CATEGORY_FLAGS = {
    'has_multiplayer': {'Multi-player', 'Online PvP', 'PvP', 'MMO'},
    'has_coop': {'Co-op', 'Online Co-op', 'Shared/Split Screen Co-op', 'LAN Co-op'},
    'has_achievements': {'Steam Achievements'},
    'has_workshop': {'Steam Workshop'},
    'has_cloud': {'Steam Cloud'},
    'has_trading_cards': {'Steam Trading Cards'},
    'has_in_app_purchases': {'In-App Purchases'},
}

TAG_RE = re.compile(r'<[^>]+>')
ROMAN_SEQUEL_RE = re.compile(r'\b(II|III|IV|V|VI|VII|VIII|IX|X)\b')
DIGIT_SEQUEL_RE = re.compile(r'\b([2-9]|1[0-9])\b')


def strip_html(text: str) -> str:
    return re.sub(r'\s+', ' ', html.unescape(TAG_RE.sub(' ', text or ''))).strip()


def parse_size_gb(text: str, keyword_re: str):
    m = re.search(keyword_re + r'[^0-9]{0,40}?(\d+(?:[.,]\d+)?)\s*(GB|MB|G|M|TB)', text, flags=re.IGNORECASE)
    if not m:
        return np.nan
    value = float(m.group(1).replace(',', '.'))
    unit = m.group(2).upper()
    if unit in ('MB', 'M'):
        value /= 1024
    elif unit == 'TB':
        value *= 1024
    return value


def parse_languages(raw: str):
    raw = raw or ''
    n_audio = raw.count('<strong>*</strong>')
    if 'languages with full audio support' in raw:
        n_audio -= 1
    text = strip_html(raw.split('<br>')[0]).replace('*', '')
    langs = [l.strip() for l in text.split(',') if l.strip()]
    return len(langs), max(n_audio, 0)


def parse_owners_lower(owners: str) -> float:
    try:
        return float(owners.split('..')[0].replace(',', '').strip())
    except (AttributeError, ValueError):
        return np.nan


def parse_release(date_str: str):
    ts = pd.to_datetime(date_str, errors='coerce', format='mixed')
    return ts


def build() -> pd.DataFrame:
    spy = {}
    with (RAW / 'steamspy_all.jsonl').open(encoding='utf-8') as file:
        for record in map(json.loads, file):
            spy.update(record['data'])
    publisher_counts = Counter(v.get('publisher', '') for v in spy.values())
    developer_counts = Counter(v.get('developer', '') for v in spy.values())

    rows = []
    with (RAW / 'store_appdetails.jsonl').open(encoding='utf-8') as file:
        records = {rec['appid']: rec for rec in map(json.loads, file) if rec.get('success') and rec.get('data')}
    for rec in records.values():
        d = rec.get('data')
        if d.get('type') != 'game':
            continue
        s = spy.get(str(rec['appid']))
        if s is None or s['positive'] + s['negative'] <= 0:
            continue

        genres = [g['description'] for g in d.get('genres', [])]
        categories = {c['description'] for c in d.get('categories', [])}
        platforms = d.get('platforms', {})
        release = parse_release(d.get('release_date', {}).get('date', ''))
        pc_req = d.get('pc_requirements', {})
        pc_min = strip_html(pc_req.get('minimum', '') if isinstance(pc_req, dict) else '')
        developers = d.get('developers', []) or []
        publishers = d.get('publishers', []) or []
        n_lang, n_audio = parse_languages(d.get('supported_languages', ''))
        short_desc = strip_html(d.get('short_description', ''))
        about = strip_html(d.get('about_the_game', ''))
        name = d.get('name', '')
        price = d.get('price_overview', {}) or {}

        row = {
            'appid': rec['appid'],
            'name': name,
            'positive': s['positive'],
            'negative': s['negative'],
            'main_genre': genres[0] if genres else 'Unknown',
            'genres': ';'.join(genres),
            'controller_support': d.get('controller_support', 'none'),
            'required_age': str(d.get('required_age', 0)),
            'self_published': int(bool(set(developers) & set(publishers))),
            'is_free': int(bool(d.get('is_free', False))),
            'has_mac': int(bool(platforms.get('mac'))),
            'has_linux': int(bool(platforms.get('linux'))),
            'price_usd': price.get('initial', int(s.get('initialprice') or 0)) / 100,
            'discount_pct': price.get('discount_percent', int(s.get('discount') or 0)),
            'release_date': release.date().isoformat() if not pd.isna(release) else None,
            'owners_lower': parse_owners_lower(s.get('owners')),
            'ccu': s.get('ccu', 0),
            'n_genres': len(genres),
            'n_categories': len(categories),
            'n_languages': n_lang,
            'n_audio_languages': n_audio,
            'n_dlc': len(d.get('dlc', []) or []),
            'n_achievements': (d.get('achievements') or {}).get('total', 0),
            'n_screenshots': len(d.get('screenshots', []) or []),
            'n_movies': len(d.get('movies', []) or []),
            'metacritic': (d.get('metacritic') or {}).get('score', np.nan),
            'ram_gb': parse_size_gb(pc_min, r'(?:Memory|RAM)\s*:'),
            'storage_gb': parse_size_gb(pc_min, r'(?:Storage|Hard Drive|Hard Disk Space|Disk Space|HDD)\s*:'),
            'publisher_n_games': max(publisher_counts.get(s.get('publisher', ''), 0), 1),
            'developer_n_games': max(developer_counts.get(s.get('developer', ''), 0), 1),
            'short_description': short_desc,
            'about_len_words': len(about.split()),
            'name_len': len(name),
            'is_sequel': int(bool(ROMAN_SEQUEL_RE.search(name) or DIGIT_SEQUEL_RE.search(name))),
        }
        for flag, names in CATEGORY_FLAGS.items():
            row[flag] = int(bool(categories & names))
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = build()
    if df.empty:
        raise ValueError('No valid games found. Existing dataset was not changed.')
    with tempfile.TemporaryDirectory(dir=OUT.parent) as temp:
        path = Path(temp) / OUT.name
        df.to_csv(path, index=False)
        path.replace(OUT)
    print(df.shape)
    print(df.head())
