import argparse
import http.client
import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

DATA_DIR = Path(__file__).parent / 'data' / 'raw'
SPY_FILE = DATA_DIR / 'steamspy_all.jsonl'
STORE_FILE = DATA_DIR / 'store_appdetails.jsonl'

USER_AGENT = 'itmo-ml-lab1-parser/1.0 (educational)'
STORE_DELAY = 1.6
SPY_PAGE_DELAY = 61


def get_json(url: str, retries: int = 5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            wait = 90 if e.code in (429, 403) else 10
            reason = f'HTTP {e.code}'
        except (OSError, ValueError, http.client.HTTPException) as e:
            wait = 10
            reason = f'{type(e).__name__}: {e}'
        if attempt + 1 == retries:
            print(f'{reason} for {url}, giving up', flush=True)
            break
        print(f'{reason} for {url}, sleep {wait}s', flush=True)
        time.sleep(wait)
    return None


def cached_records(path: Path, *, resume: bool = False) -> Iterator[dict]:
    with path.open('r+b' if resume else 'rb') as cache:
        for line in cache:
            if line.endswith(b'\n'):
                yield json.loads(line)
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if resume:
                    cache.truncate(cache.tell() - len(line))
                return
            if resume:
                cache.write(b'\n')
            yield record


def load_steamspy(pages: int) -> dict:
    done = {}
    if SPY_FILE.exists():
        for rec in cached_records(SPY_FILE, resume=True):
            if 0 <= rec['page'] < pages:
                done[rec['page']] = rec['data']
    for page in range(pages):
        if page in done:
            continue
        print(f'SteamSpy page {page}', flush=True)
        data = get_json(f'https://steamspy.com/api.php?request=all&page={page}')
        if data:
            done[page] = data
            with SPY_FILE.open('a', encoding='utf-8') as f:
                f.write(json.dumps({'page': page, 'data': data}) + '\n')
        if page != pages - 1:
            time.sleep(SPY_PAGE_DELAY)
    apps = {}
    for page in sorted(done):
        apps.update(done[page])
    return apps


def completed_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {r['appid'] for r in cached_records(path, resume=True) if r.get('success') and r.get('data')}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--pages', type=int, default=6)
    parser.add_argument('--n-games', type=int, default=1800)
    parser.add_argument('--min-reviews', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.pages, args.n_games, args.min_reviews) < 1:
        parser.error('pages, n-games and min-reviews must be positive')

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    apps = load_steamspy(args.pages)
    print(f'SteamSpy apps: {len(apps)}', flush=True)

    candidates = sorted(
        int(a) for a, v in apps.items()
        if v['positive'] + v['negative'] >= args.min_reviews
    )
    random.Random(args.seed).shuffle(candidates)
    candidates = candidates[:args.n_games]

    fetched = completed_ids(STORE_FILE)

    todo = [a for a in candidates if a not in fetched]
    print(f'to fetch: {len(todo)} (already have {len(fetched)})', flush=True)
    for i, appid in enumerate(todo):
        data = get_json(f'https://store.steampowered.com/api/appdetails?appids={appid}&l=english&cc=us')
        payload = (data or {}).get(str(appid), {})
        if not payload.get('success') or not payload.get('data'):
            time.sleep(STORE_DELAY)
            continue
        with STORE_FILE.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'appid': appid, 'success': payload.get('success', False),
                                'data': payload.get('data')}) + '\n')
        if i % 50 == 0:
            print(f'[{i}/{len(todo)}] appid={appid}', flush=True)
        time.sleep(STORE_DELAY)
    print('done', flush=True)


if __name__ == '__main__':
    main()
