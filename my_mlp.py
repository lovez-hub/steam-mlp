from itertools import pairwise
from numbers import Integral, Real

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, check_X_y, validate_data

EPS = 1e-12


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


ACTIVATIONS = {
    'sigmoid': (_sigmoid, lambda a, z: a * (1.0 - a)),
    'tanh': (np.tanh, lambda a, z: 1.0 - a ** 2),
    'relu': (lambda z: np.maximum(z, 0.0), lambda a, z: (z > 0).astype(z.dtype)),
}


def _metric_arrays(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError('Expected two non-empty vectors of equal length')
    if not np.all((y == 0) | (y == 1)) or not np.isfinite(p).all():
        raise ValueError('Expected binary targets and finite scores')
    return y, p


def log_loss(y, p) -> float:
    y, p = _metric_arrays(y, p)
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def roc_auc(y, p) -> float:
    y, p = _metric_arrays(y, p)
    ranks = rankdata(p)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        raise ValueError('ROC AUC requires both classes')
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class MyMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(64,), activation='relu', learning_rate=1e-3,
                 alpha=1e-4, batch_size=64, max_epochs=200, optimizer='adam', momentum=0.9,
                 dropout=0.0, early_stopping=False, patience=15, validation_fraction=0.15,
                 random_state=None, verbose=False):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.optimizer = optimizer
        self.momentum = momentum
        self.dropout = dropout
        self.early_stopping = early_stopping
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.verbose = verbose

    def _init_params(self, n_features):
        sizes = [n_features, *self.hidden_layer_sizes, 1]
        self.weights_, self.biases_ = [], []
        for fan_in, fan_out in pairwise(sizes):
            if self.activation == 'relu':
                w = self._rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            else:
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                w = self._rng.uniform(-limit, limit, size=(fan_in, fan_out))
            self.weights_.append(w)
            self.biases_.append(np.zeros(fan_out))

    def _init_optimizer(self):
        self._vel_w = [np.zeros_like(w) for w in self.weights_]
        self._vel_b = [np.zeros_like(b) for b in self.biases_]
        self._sq_w = [np.zeros_like(w) for w in self.weights_]
        self._sq_b = [np.zeros_like(b) for b in self.biases_]
        self._t = 0

    def _forward(self, X, train=False):
        act, _ = ACTIVATIONS[self.activation]
        a = X
        cache = [(None, a, None)]
        n_layers = len(self.weights_)
        for i, (w, b) in enumerate(zip(self.weights_, self.biases_)):
            z = a @ w + b
            if i == n_layers - 1:
                a = _sigmoid(z)
                cache.append((z, a, None))
            else:
                a = act(z)
                mask = None
                if train and self.dropout > 0:
                    mask = (self._rng.random(a.shape) >= self.dropout) / (1.0 - self.dropout)
                    a = a * mask
                cache.append((z, a, mask))
        return a.ravel(), cache

    def _backward(self, cache, y):
        _, d_act = ACTIVATIONS[self.activation]
        m = y.shape[0]
        grads_w = [None] * len(self.weights_)
        grads_b = [None] * len(self.biases_)
        p = cache[-1][1]
        delta = (p - y.reshape(-1, 1)) / m
        for i in range(len(self.weights_) - 1, -1, -1):
            a_prev = cache[i][1]
            grads_w[i] = a_prev.T @ delta + self.alpha * self.weights_[i] / m
            grads_b[i] = delta.sum(axis=0)
            if i > 0:
                z_prev, a_prev_act, mask = cache[i]
                da = delta @ self.weights_[i].T
                if mask is not None:
                    da = da * mask
                    a_clean = np.divide(a_prev_act, mask, out=np.zeros_like(a_prev_act), where=mask != 0)
                else:
                    a_clean = a_prev_act
                delta = da * d_act(a_clean, z_prev)
        return grads_w, grads_b

    def _loss(self, y, p, m):
        l2 = 0.5 * self.alpha * sum((w ** 2).sum() for w in self.weights_) / m
        return log_loss(y, p) + l2

    def _step(self, grads_w, grads_b):
        lr = self.learning_rate
        self._t += 1
        params = list(zip(self.weights_, grads_w, self._vel_w, self._sq_w)) + \
            list(zip(self.biases_, grads_b, self._vel_b, self._sq_b))
        for param, g, vel, sq in params:
            if self.optimizer == 'sgd':
                vel *= self.momentum
                vel -= lr * g
                param += vel
            elif self.optimizer == 'adam':
                b1, b2 = 0.9, 0.999
                vel *= b1
                vel += (1 - b1) * g
                sq *= b2
                sq += (1 - b2) * g ** 2
                v_hat = vel / (1 - b1 ** self._t)
                s_hat = sq / (1 - b2 ** self._t)
                param -= lr * v_hat / (np.sqrt(s_hat) + 1e-8)
            else:
                raise ValueError(f'unknown optimizer {self.optimizer}')

    def _check_options(self):
        if self.activation not in ACTIVATIONS:
            raise ValueError(f'unknown activation {self.activation}')
        if self.optimizer not in ('adam', 'sgd'):
            raise ValueError(f'unknown optimizer {self.optimizer}')
        for name in ('batch_size', 'max_epochs', 'patience'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.hidden_layer_sizes, (tuple, list)) or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1
            for n in self.hidden_layer_sizes
        ):
            raise ValueError('hidden_layer_sizes must be a sequence of positive integers')
        for name in ('learning_rate', 'alpha', 'dropout', 'momentum', 'validation_fraction'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if self.learning_rate <= 0 or self.alpha < 0:
            raise ValueError('learning_rate must be positive and alpha non-negative')
        if not 0 <= self.dropout < 1 or not 0 <= self.momentum <= 1:
            raise ValueError('dropout must be in [0, 1) and momentum in [0, 1]')
        if not 0 < self.validation_fraction < 1:
            raise ValueError('validation_fraction must be in (0, 1)')

    @staticmethod
    def _check_labels(y):
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError('Expected both binary classes 0 and 1')

    def fit(self, X, y, eval_sets=None):
        self._check_options()
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        self._check_labels(y)
        y = y.astype(float)
        if self.early_stopping and np.bincount(y.astype(int)).min() < 2:
            raise ValueError('Early stopping requires at least two samples per class')
        checked = {}
        for name, (xe, ye) in (eval_sets or {}).items():
            if name in ('train', 'train_batch'):
                raise ValueError(f'Reserved evaluation set name: {name}')
            xe, ye = check_X_y(xe, ye, dtype=float, y_numeric=True)
            self._check_labels(ye)
            if xe.shape[1] != X.shape[1]:
                raise ValueError(f'Unexpected feature count in {name}')
            checked[name] = (xe, ye.astype(float))

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.__dict__.pop('best_epoch_', None)
        self._rng = np.random.default_rng(self.random_state)
        self._init_params(X.shape[1])
        self._init_optimizer()

        X_es = y_es = None
        if self.early_stopping:
            idx_pos = self._rng.permutation(np.where(y == 1)[0])
            idx_neg = self._rng.permutation(np.where(y == 0)[0])
            n_pos = max(1, int(len(idx_pos) * self.validation_fraction))
            n_neg = max(1, int(len(idx_neg) * self.validation_fraction))
            es_idx = np.concatenate([idx_pos[:n_pos], idx_neg[:n_neg]])
            tr_idx = np.concatenate([idx_pos[n_pos:], idx_neg[n_neg:]])
            X_es, y_es, X, y = X[es_idx], y[es_idx], X[tr_idx], y[tr_idx]

        self.history_ = {'train_batch_loss': []}
        for name in ['train', *checked]:
            self.history_[f'{name}_loss'] = []
            self.history_[f'{name}_auc'] = []

        best_loss, best_params, bad_epochs = np.inf, None, 0
        n = X.shape[0]
        for epoch in range(self.max_epochs):
            perm = self._rng.permutation(n)
            batch_losses = []
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                p, cache = self._forward(X[idx], train=True)
                batch_losses.append(self._loss(y[idx], p, len(idx)))
                gw, gb = self._backward(cache, y[idx])
                self._step(gw, gb)
            self.history_['train_batch_loss'].append(float(np.mean(batch_losses)))

            for name, (Xe, ye) in [('train', (X, y)), *checked.items()]:
                pe = self._forward(Xe)[0]
                self.history_[f'{name}_loss'].append(log_loss(ye, pe))
                self.history_[f'{name}_auc'].append(roc_auc(ye, pe))

            if self.early_stopping:
                es_loss = log_loss(y_es, self._forward(X_es)[0])
                if es_loss < best_loss - 1e-5:
                    best_loss, bad_epochs = es_loss, 0
                    best_params = ([w.copy() for w in self.weights_], [b.copy() for b in self.biases_])
                    self.best_epoch_ = epoch
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.patience:
                        break
            if self.verbose and epoch % 10 == 0:
                print(f'epoch {epoch}: loss {self.history_["train_batch_loss"][-1]:.4f}')

        if self.early_stopping and best_params is not None:
            self.weights_, self.biases_ = best_params
        self.n_epochs_ = epoch + 1
        return self

    def decision_function(self, X) -> np.ndarray:
        check_is_fitted(self, 'n_epochs_')
        X = validate_data(self, X, reset=False, dtype=float)
        _, cache = self._forward(X)
        return cache[-1][0].ravel()

    def predict_proba(self, X) -> np.ndarray:
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)
