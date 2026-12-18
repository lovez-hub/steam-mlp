import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_YEAR = 2026

DESC_KEYWORDS = {
    'kw_story': r'\bstory|narrative',
    'kw_open_world': r'open[- ]world',
    'kw_roguelike': r'rogue[- ]?(?:like|lite)',
    'kw_survival': r'\bsurviv',
    'kw_puzzle': r'\bpuzzle',
    'kw_horror': r'\bhorror|terrify|scary',
    'kw_online': r'\bonline|multiplayer|pvp',
    'kw_free_to_play': r'free[- ]to[- ]play',
    'kw_anime': r'\banime|visual novel',
    'kw_sim': r'\bsimulat|tycoon|management',
}

GENRE_PRIORITY = ['Racing', 'Sports', 'Massively Multiplayer', 'RPG', 'Strategy', 'Simulation',
                  'Adventure', 'Casual', 'Action', 'Free To Play', 'Indie', 'Early Access']
GENRE_FLAGS = {'genre_indie': 'Indie', 'genre_early_access': 'Early Access', 'genre_action': 'Action',
               'genre_adventure': 'Adventure', 'genre_rpg': 'RPG', 'genre_strategy': 'Strategy',
               'genre_simulation': 'Simulation', 'genre_casual': 'Casual', 'genre_mmo': 'Massively Multiplayer'}


def pick_main_genre(genres: str) -> str:
    gs = set(str(genres).split(';')) if isinstance(genres, str) and genres else set()
    for g in GENRE_PRIORITY:
        if g in gs:
            return g
    return 'Other'


def add_features(df: pd.DataFrame, positive_threshold: float = 0.85) -> pd.DataFrame:
    df = df.copy()
    if not 0 <= positive_threshold <= 1:
        raise ValueError('positive_threshold must be between 0 and 1')
    counts = df[['positive', 'negative']].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError('Review counts must be non-negative integers')
    n_reviews = counts.sum(axis=1)
    if (n_reviews == 0).any():
        raise ValueError('A game without reviews has no defined target')
    df['pos_ratio'] = counts[:, 0] / n_reviews
    df['target'] = (df['pos_ratio'] >= positive_threshold).astype(int)

    release = pd.to_datetime(df['release_date'], errors='coerce')
    df['release_year'] = release.dt.year
    df['game_age_years'] = DATA_YEAR - release.dt.year - (release.dt.month - 1) / 12
    df['release_month_sin'] = np.sin(2 * np.pi * release.dt.month / 12)
    df['release_month_cos'] = np.cos(2 * np.pi * release.dt.month / 12)

    age = pd.to_numeric(df['required_age'], errors='coerce').fillna(0)
    df['age_rating'] = pd.cut(age, bins=[-1, 0, 12, 16, 100], labels=['all', '12+', '16+', '18+']).astype(str)

    desc = df['short_description'].fillna('').str.lower()
    df['desc_len_words'] = desc.str.split().str.len()
    for name, pattern in DESC_KEYWORDS.items():
        df[name] = desc.str.contains(pattern, regex=True).astype(int)

    df['main_genre'] = df['genres'].apply(pick_main_genre)
    genre_sets = df['genres'].fillna('').str.split(';').apply(set)
    for name, genre in GENRE_FLAGS.items():
        df[name] = genre_sets.apply(lambda gs, genre=genre: int(genre in gs))

    df['has_metacritic'] = df['metacritic'].notna().astype(int)
    df['n_platforms'] = 1 + df['has_mac'] + df['has_linux']
    return df


def split_games(raw: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if raw['appid'].isna().any():
        raise ValueError('Every game needs an appid')
    games = add_features(raw.drop_duplicates('appid', keep='last'))
    development, test = train_test_split(
        games, test_size=0.2, stratify=games['target'], random_state=seed
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=development['target'], random_state=seed
    )
    return train, validation, test


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = {c: set(X[c].value_counts()[lambda s: s >= self.min_count].index) for c in X.columns}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, keep in self.keep_.items():
            X[c] = X[c].where(X[c].isin(keep), 'Other')
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else list(self.keep_))


class IQRClipper(TransformerMixin, BaseEstimator):
    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def log1p_frame(X):
    return np.log1p(np.asarray(X, dtype=float))


def make_preprocessor(numeric_cols, skewed_cols, binary_cols, categorical_cols, iqr_k=1.5):
    from sklearn.preprocessing import FunctionTransformer

    columns = [*numeric_cols, *skewed_cols, *binary_cols, *categorical_cols]
    forbidden = {'appid', 'positive', 'negative', 'n_reviews', 'pos_ratio', 'target'}.intersection(columns)
    if forbidden:
        raise ValueError(f'Excluded identifiers or target-derived features: {sorted(forbidden)}')
    if len(set(columns)) != len(columns):
        raise ValueError('Each feature may appear only once')

    skewed_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=False)),
        ('log', FunctionTransformer(log1p_frame, feature_names_out='one-to-one')),
        ('clip', IQRClipper(k=iqr_k)),
        ('scale', StandardScaler()),
    ])
    numeric_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('clip', IQRClipper(k=iqr_k)),
        ('scale', StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ('rare', RareCategoryGrouper(min_count=20)),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('skewed', skewed_pipe, skewed_cols),
        ('num', numeric_pipe, numeric_cols),
        ('bin', 'passthrough', binary_cols),
        ('cat', categorical_pipe, categorical_cols),
    ])
