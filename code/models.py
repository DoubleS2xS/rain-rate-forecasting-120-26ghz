"""Forecasting models: rain rate h minutes ahead from the five most recent 1-min rain rates.

    Persistence  R^(t+h) = R(t)
    AR(5)        linear autoregression on the five rain rates (ordinary least squares)
    GBM          histogram gradient boosting (scikit-learn), features: 5 rain rates, 4 differences, mean
    MLP          two hidden layers of 64 ReLU units (Keras 3, JAX backend)
    LSTM         one LSTM layer of 32 units
    GRU          one GRU layer of 32 units

All learned models except AR(5) predict the change R(t+h) - R(t) (squared-error loss; the inputs of
the networks are standardised ln(1 + R) values), so a model that learns nothing returns persistence.
Forecasts are clipped at 0 mm/h.  Early stopping and model selection use the validation years only.
"""
from __future__ import annotations

import os

os.environ.setdefault('KERAS_BACKEND', 'jax')

import numpy as np                                                  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor          # noqa: E402

MODEL_NAMES = ('Persistence', 'AR(5)', 'GBM', 'MLP', 'LSTM', 'GRU')


class Persistence:
    name = 'Persistence'

    def fit(self, X, y, Xv=None, yv=None, seed=0):
        return self

    def predict(self, X):
        return X[:, -1].astype(np.float64)


class AR5:
    name = 'AR(5)'

    def fit(self, X, y, Xv=None, yv=None, seed=0):
        A = np.c_[X.astype(np.float64), np.ones(len(X))]
        self.coef = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)[0]
        return self

    def predict(self, X):
        return np.maximum(np.c_[X.astype(np.float64), np.ones(len(X))] @ self.coef, 0.0)


def gbm_features(X):
    X = X.astype(np.float64)
    return np.c_[X, np.diff(X, axis=1), X.mean(axis=1)]


class GBM:
    name = 'GBM'

    def __init__(self, **kw):
        self.kw = dict(loss='squared_error', learning_rate=0.05, max_iter=2000, max_leaf_nodes=31,
                       min_samples_leaf=100, l2_regularization=1.0, early_stopping=True,
                       n_iter_no_change=30, tol=1e-7)
        self.kw.update(kw)

    def fit(self, X, y, Xv, yv, seed=0):
        self.m = HistGradientBoostingRegressor(random_state=seed, **self.kw)
        self.m.fit(gbm_features(X), y - X[:, -1], X_val=gbm_features(Xv), y_val=yv - Xv[:, -1])
        self.n_iter_ = self.m.n_iter_
        return self

    def predict(self, X):
        return np.maximum(X[:, -1] + self.m.predict(gbm_features(X)), 0.0)


class KerasNet:
    """MLP, LSTM or GRU trained with Adam on the standardised change of rain rate."""

    def __init__(self, kind: str, units: int = 32, hidden: int = 64, batch: int = 1024,
                 epochs: int = 100, patience: int = 8, lr: float = 1e-3):
        self.name = kind
        self.kind, self.units, self.hidden = kind, units, hidden
        self.batch, self.epochs, self.patience, self.lr = batch, epochs, patience, lr

    def _inputs(self, X):
        z = (np.log1p(X.astype(np.float64)) - self.mu) / self.sd
        z = z.astype(np.float32)
        return z if self.kind == 'MLP' else z[:, :, None]

    def _build(self, L):
        import keras
        from keras import layers
        if self.kind == 'MLP':
            inp = keras.Input((L,))
            x = layers.Dense(self.hidden, activation='relu')(inp)
            x = layers.Dense(self.hidden, activation='relu')(x)
        else:
            inp = keras.Input((L, 1))
            cell = layers.LSTM if self.kind == 'LSTM' else layers.GRU
            x = cell(self.units)(inp)
        out = layers.Dense(1)(x)
        m = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(self.lr), loss='mse')
        return m

    def fit(self, X, y, Xv, yv, seed=0):
        import keras
        keras.utils.set_random_seed(seed)
        lx = np.log1p(X.astype(np.float64))
        self.mu, self.sd = float(lx.mean()), float(lx.std())
        d = (y - X[:, -1]).astype(np.float64)
        self.dsd = float(d.std())
        tv = ((yv - Xv[:, -1]) / self.dsd).astype(np.float32)
        self.m = self._build(X.shape[1])
        cb = keras.callbacks.EarlyStopping(monitor='val_loss', patience=self.patience,
                                           restore_best_weights=True)
        hist = self.m.fit(self._inputs(X), (d / self.dsd).astype(np.float32), batch_size=self.batch,
                          epochs=self.epochs, validation_data=(self._inputs(Xv), tv), callbacks=[cb],
                          verbose=0, shuffle=True)
        self.epochs_run = len(hist.history['loss'])
        self.best_val = float(np.min(hist.history['val_loss']))
        return self

    def predict(self, X):
        dz = self.m.predict(self._inputs(X), batch_size=16384, verbose=0)[:, 0].astype(np.float64)
        return np.maximum(X[:, -1] + dz * self.dsd, 0.0)


def make(name: str):
    return {'Persistence': Persistence, 'AR(5)': AR5, 'GBM': GBM}.get(name, None)() \
        if name in ('Persistence', 'AR(5)', 'GBM') else KerasNet(name)
