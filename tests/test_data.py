import http.client
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import build_dataset
import features
import steam_parser
from features import add_features, make_preprocessor


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(Path(__file__).resolve().parents[1] / 'data/steam_games.csv')

    def test_stratified_partitions_do_not_share_games(self):
        raw = pd.concat([self.raw, self.raw.iloc[:8]], ignore_index=True)
        partitions = features.split_games(raw)
        self.assertEqual(list(map(len, partitions)), [1077, 360, 360])
        self.assertEqual(pd.concat(partitions)['appid'].nunique(), len(self.raw))
        for first, second in zip(partitions, features.split_games(raw)):
            self.assertListEqual(first.appid.tolist(), second.appid.tolist())
            self.assertEqual(set(first.target), {0, 1})

    def test_zero_reviews_are_not_negative_labels(self):
        for positive, negative in [(0, 0), (-1, 2), (np.nan, 3)]:
            with self.assertRaises(ValueError):
                add_features(self.raw.iloc[:1].assign(positive=positive, negative=negative))
        raw = self.raw.iloc[:2].assign(positive=[85, 84], negative=[15, 16])
        self.assertEqual(add_features(raw).target.tolist(), [1, 0])

    def test_preprocessing_is_independent_of_holdout_values(self):
        train, valid, test = features.split_games(self.raw)
        prep = make_preprocessor(['metacritic'], ['price_usd'], ['is_free'], ['main_genre'])
        transformed = prep.fit_transform(train)
        held_out = pd.concat([valid, test]).assign(main_genre='Unseen', price_usd=1e10)
        values = prep.transform(held_out)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values.shape[1], transformed.shape[1])
        np.testing.assert_array_equal(transformed, prep.transform(train))
        self.assertFalse(any('Unseen' in field for field in prep.get_feature_names_out()))

    def test_preprocessor_rejects_review_derived_inputs(self):
        for name in ('positive', 'negative', 'target', 'pos_ratio'):
            with self.assertRaises(ValueError):
                make_preprocessor([], [], [name], [])

    def test_provider_retries_do_not_add_duplicate_games(self):
        with tempfile.TemporaryDirectory() as path, patch.object(build_dataset, 'RAW', Path(path)):
            spy = {'page': 0, 'data': {'7': {'positive': 8, 'negative': 2}}}
            (Path(path) / 'steamspy_all.jsonl').write_text(json.dumps(spy))
            rows = [{'appid': 7, 'success': True, 'data': {'type': 'game', 'name': name}}
                    for name in ('First', 'Latest')]
            (Path(path) / 'store_appdetails.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            self.assertEqual(build_dataset.build()['name'].tolist(), ['Latest'])

    def test_page_limit_also_applies_to_cached_pages(self):
        with tempfile.TemporaryDirectory() as path:
            cache = Path(path) / 'pages.jsonl'
            cache.write_text(''.join(json.dumps({'page': i, 'data': {str(i): {}}}) + '\n' for i in range(3)))
            with patch.object(steam_parser, 'SPY_FILE', cache):
                self.assertEqual(set(steam_parser.load_steamspy(1)), {'0'})

    def test_transient_store_failures_are_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as path:
            cache = Path(path) / 'store.jsonl'
            records = [{'appid': 7, 'success': False}, {'appid': 8, 'success': True, 'data': {'type': 'game'}}]
            cache.write_text(''.join(json.dumps(r) + '\n' for r in records))
            self.assertEqual(steam_parser.completed_ids(cache), {8})

    def test_interrupted_response_is_retried_without_sleeping_after_last_attempt(self):
        partial = MagicMock()
        partial.__enter__.return_value.read.side_effect = http.client.IncompleteRead(b'{')
        with patch('urllib.request.urlopen', side_effect=[partial, io.BytesIO(b'{"ok":1}')]) as request, \
                patch('time.sleep') as wait:
            self.assertEqual(steam_parser.get_json('https://example.test/data', retries=2), {'ok': 1})
            self.assertEqual(request.call_count, 2)
            wait.assert_called_once_with(10)
        with patch('urllib.request.urlopen', return_value=partial), patch('time.sleep') as wait:
            self.assertIsNone(steam_parser.get_json('https://example.test/data', retries=1))
            wait.assert_not_called()

    def test_resume_keeps_an_unterminated_valid_page_and_replaces_only_a_partial_tail(self):
        page = json.dumps({'page': 0, 'data': {'7': {}}}).encode()
        for tail in (b'', b'\n{"page":1,', b'\n{"bad":"\xe2'):
            with self.subTest(tail=tail), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'steamspy_all.jsonl'
                path.write_bytes(page + tail)
                with patch.object(steam_parser, 'SPY_FILE', path), \
                        patch.object(steam_parser, 'get_json', return_value={'8': {}}) as get:
                    self.assertEqual(set(steam_parser.load_steamspy(2)), {'7', '8'})
                    self.assertEqual(set(steam_parser.load_steamspy(2)), {'7', '8'})
                    self.assertEqual(get.call_count, 1)
                self.assertEqual([json.loads(line)['page'] for line in path.read_bytes().splitlines()], [0, 1])

    def test_incomplete_store_tail_is_ignored_when_building_and_repaired_on_resume(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(build_dataset, 'RAW', Path(directory)):
            root = Path(directory)
            page = {'page': 0, 'data': {'7': {'positive': 8, 'negative': 2}}}
            spy = root / 'steamspy_all.jsonl'
            spy.write_text(json.dumps(page) + '\n{')
            cache = root / 'store_appdetails.jsonl'
            row = {'appid': 7, 'success': True, 'data': {'type': 'game', 'name': 'First'}}
            cache.write_text(json.dumps(row) + '\n{"appid":')
            before = cache.read_bytes()
            self.assertEqual(build_dataset.build()['appid'].tolist(), [7])
            self.assertEqual(cache.read_bytes(), before)
            self.assertEqual(steam_parser.completed_ids(cache), {7})
            self.assertEqual(cache.read_text(), json.dumps(row) + '\n')

    def test_resume_refuses_corruption_in_a_complete_record(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'store_appdetails.jsonl'
            for data in (b'{\n', b'{\n{"appid":1}\n'):
                cache.write_bytes(data)
                with self.assertRaises(json.JSONDecodeError):
                    steam_parser.completed_ids(cache)
                self.assertEqual(cache.read_bytes(), data)
