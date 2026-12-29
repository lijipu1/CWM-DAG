"""Lossless CPU storage for immutable history observations in full replay.

This changes storage only. Sampling reconstructs every feature of every slot
as float32, including negative zero and nonfinite bit patterns. Mutable RSSM
posterior entries remain ordinary dense arrays in ReplayContext.
"""
from __future__ import annotations

import operator

import numpy as np


class LosslessHistory:
    """Immutable [time, slot, feature] array with explicit time indexing.

Rows containing only positive-zero bits need no payload. A dense fallback
avoids increasing storage for busy scenes. No mask, threshold, quantization,
vehicle selection, frame removal, or random draw is used.
"""

    def __init__(self, history):
        if not isinstance(history, np.ndarray) or history.dtype != np.dtype('float32'):
            raise TypeError('History must be a native float32 ndarray')
        if history.ndim != 3 or any(n <= 0 for n in history.shape[1:]):
            raise ValueError('History must have shape [time, slot, feature]')
        self.shape = history.shape
        self.dtype = history.dtype
        self.ndim = history.ndim
        self.nbytes = history.nbytes
        rows = np.ascontiguousarray(history).reshape(-1, self.shape[-1])
        present = np.any(rows.view(np.uint32) != 0, axis=-1)
        index_dtype = np.uint32 if len(rows) <= np.iinfo(np.uint32).max else np.uint64
        nonzero_rows = int(present.sum())
        sparse_bytes = nonzero_rows * (rows.shape[-1] * self.dtype.itemsize + np.dtype(index_dtype).itemsize)
        self._dense = self._indices = self._values = None
        if sparse_bytes < self.nbytes:
            self._indices = np.flatnonzero(present).astype(index_dtype)
            self._values = rows[present].copy()
            self._indices.flags.writeable = self._values.flags.writeable = False
            self.stored_nbytes = self._indices.nbytes + self._values.nbytes
            self.storage = 'lossless_rows'
        else:
            self._dense = np.array(history, copy=True, order='C')
            self._dense.flags.writeable = False
            self.stored_nbytes = self._dense.nbytes
            self.storage = 'dense_fallback'

    def __len__(self):
        return self.shape[0]

    def _window(self, start, stop):
        if self._dense is not None:
            return self._dense[start:stop].copy()
        nslots, features = self.shape[1:]
        result = np.zeros((stop - start, nslots, features), dtype=self.dtype)
        lower, upper = self._indices.searchsorted((start * nslots, stop * nslots))
        indices = self._indices[lower:upper].astype(np.int64) - start * nslots
        result.reshape(-1, features)[indices] = self._values[lower:upper]
        return result

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                return self._window(start, max(start, stop))
            frames = range(start, stop, step)
            if not frames:
                return np.zeros((0, *self.shape[1:]), dtype=self.dtype)
            return np.stack([self._window(t, t + 1)[0] for t in frames])
        if isinstance(key, (bool, np.bool_)):
            raise TypeError('History supports integer or slice time indexing only')
        try:
            index = operator.index(key)
        except TypeError as exc:
            raise TypeError('History supports integer or slice time indexing only') from exc
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError('History time index out of range')
        return self._window(index, index + 1)[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError('Use an explicit history time slice to materialize observations')


def storage_summary(episodes):
    histories = [e['history'] for e in episodes]
    return dict(episodes=len(histories),
                logical_history_bytes=sum(h.nbytes for h in histories),
                stored_history_bytes=sum(h.stored_nbytes if isinstance(h, LosslessHistory) else h.nbytes
                                         for h in histories),
                sparse_episodes=sum(isinstance(h, LosslessHistory) and h.storage == 'lossless_rows'
                                    for h in histories),
                dense_fallback_episodes=sum(isinstance(h, LosslessHistory) and h.storage == 'dense_fallback'
                                            for h in histories))
