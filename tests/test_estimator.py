import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from my_mlp import MyMLPClassifier, log_loss, roc_auc


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[-2., 1.], [-1., 0.], [1., 0.], [2., 1.]])
        self.y = np.array([0, 0, 1, 1])
        self.model = MyMLPClassifier(hidden_layer_sizes=(3,), max_epochs=4, random_state=8)

    def test_small_stratified_early_stop_has_a_finite_holdout(self):
        self.model.set_params(early_stopping=True)
        with np.errstate(all='raise'):
            self.model.fit(self.x, self.y)
        self.assertIn(self.model.best_epoch_, range(self.model.n_epochs_))
        self.model.set_params(early_stopping=False).fit(self.x, self.y)
        self.assertFalse(hasattr(self.model, 'best_epoch_'))

    def test_early_stop_needs_both_labels_in_both_sets(self):
        with self.assertRaisesRegex(ValueError, 'class'):
            self.model.set_params(early_stopping=True).fit(self.x[:3], self.y[:3])

    def test_invalid_hyperparameters_are_rejected_before_training(self):
        for name, value in [('dropout', 1), ('dropout', -0.5), ('batch_size', 0), ('max_epochs', 0),
                            ('hidden_layer_sizes', (0,)), ('activation', 'invalid'), ('optimizer', 'none'),
                            ('learning_rate', np.nan), ('alpha', -1), ('validation_fraction', 1)]:
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                clone(self.model).set_params(**{name: value}).fit(self.x, self.y)

    def test_schema_and_targets_are_checked(self):
        for x, y in [(self.x, [0, 1, 2, 1]), (self.x, [0] * 4), (self.x, self.y[:3]),
                     (self.x[:, 0], self.y), (self.x * np.nan, self.y)]:
            with self.subTest(shape=x.shape), self.assertRaises(ValueError):
                self.model.fit(x, y)

    def test_inference_requires_valid_inputs_and_a_fitted_model(self):
        with self.assertRaises(NotFittedError):
            self.model.predict_proba(self.x)
        self.model.fit(self.x, self.y)
        self.assertEqual(self.model.n_features_in_, self.x.shape[1])
        with self.assertRaises(ValueError):
            self.model.predict_proba(self.x[:, :1])
        with self.assertRaises(ValueError):
            self.model.predict_proba(self.x * np.nan)

    def test_reproducibility_and_score_threshold(self):
        for optimizer in ('adam', 'sgd'):
            self.model.set_params(optimizer=optimizer, dropout=0.25)
            first = self.model.fit(self.x, self.y).predict_proba(self.x)
            other = clone(self.model).fit(self.x, self.y)
            np.testing.assert_allclose(first, other.predict_proba(self.x))
            np.testing.assert_allclose(first.sum(axis=1), 1)
            np.testing.assert_array_equal(other.predict(self.x), other.decision_function(self.x) >= 0)

    def test_history_has_one_entry_per_epoch(self):
        self.model.fit(self.x, self.y, eval_sets={'val': (self.x, self.y)})
        for values in self.model.history_.values():
            self.assertEqual(len(values), self.model.n_epochs_)
            self.assertTrue(np.isfinite(values).all())
        with self.assertRaises(ValueError):
            self.model.fit(self.x, self.y, eval_sets={'train': (self.x, self.y)})
        with self.assertRaises(ValueError):
            self.model.fit(self.x, self.y, eval_sets={'val': (self.x[:, :1], self.y)})

    def test_metrics_handle_ties_and_reject_invalid_shapes(self):
        scores = [0.2, 0.5, 0.5, 0.8]
        self.assertAlmostEqual(roc_auc(self.y, scores), roc_auc_score(self.y, scores))
        with self.assertRaises(ValueError):
            roc_auc([1, 1], [0.1, 0.9])
        with self.assertRaises(ValueError):
            log_loss(self.y.reshape(-1, 1), scores)
        self.assertAlmostEqual(log_loss([0, 1], [0.5, 0.5]), np.log(2))

    def test_hidden_gradients_match_numerical_differences(self):
        for activation in ('sigmoid', 'tanh', 'relu'):
            model = clone(self.model).set_params(activation=activation, alpha=0.3).fit(self.x, self.y)
            _, cache = model._forward(self.x)
            gw, gb = model._backward(cache, self.y)
            for params, grads in ((model.weights_, gw), (model.biases_, gb)):
                for param, grad in zip(params, grads):
                    for idx in np.ndindex(param.shape):
                        before = param[idx]
                        losses = []
                        for step in (1e-6, -1e-6):
                            param[idx] = before + step
                            losses.append(model._loss(self.y, model._forward(self.x)[0], len(self.y)))
                        param[idx] = before
                        self.assertAlmostEqual(grad[idx], (losses[0] - losses[1]) / 2e-6, places=6)
