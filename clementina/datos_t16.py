"""Datasets de las optimizaciones de 16 minutos. Cada .npz guarda X crudo con TODOS los canales del dataset
(9 en t7t8, 27 en k8); con k pasos hacia atrás el modelo recibe los primeros n = 3(1+k) canales, normalizados con
el min-max de train de esos mismos canales (stats.npz). Así, k = 2 reproduce exactamente el dataset temporal.

    train, val = datasets(n_canales)        # se cachean por n

SUBSET=N (solo pruebas): N muestras de train y N//4 de val.
NUM_WORKERS_DL: procesos de carga del DataLoader (0 = en el proceso principal, como en las optimizaciones
anteriores). El orden de los lotes lo decide el sampler del proceso principal, así que no cambia los resultados.
"""
import os
import numpy as np
import torch
from torch.utils.data import Subset
from modulos.tormentaDataset import TormentaDataset
from exp_t16 import DATASET_DIR, N_CANALES_DATASET

NUM_WORKERS_DL = int(os.environ.get("NUM_WORKERS_DL", 0))

_stats = np.load(os.path.join(DATASET_DIR, "stats.npz"))
assert int(_stats["min_X"].shape[0]) == N_CANALES_DATASET, (
    f"stats.npz de {DATASET_DIR} tiene {_stats['min_X'].shape[0]} canales (se esperaban {N_CANALES_DATASET})")


class TormentaDatasetN(TormentaDataset):
    """TormentaDataset que devuelve solo los primeros n canales (y los normaliza con sus propios extremos)."""

    def __init__(self, split_dir, stats_path, n, archivos=None):
        super().__init__(split_dir, stats_path)
        if archivos is not None:
            self.files = archivos                       # reusa el listado (no vuelve a recorrer el directorio)
        assert 1 <= n <= self.min_X.shape[0], f"n={n} fuera de rango (dataset de {self.min_X.shape[0]} canales)"
        self.n = n
        self.min_X, self.max_X = self.min_X[:n], self.max_X[:n]

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        X = torch.from_numpy(np.ascontiguousarray(data["X"][:self.n], dtype=np.float32))
        y = torch.from_numpy(np.asarray(data["y"], dtype=np.float32)).unsqueeze(0)
        X = (X - self.min_X) / (self.max_X - self.min_X + 1e-8)          # igual que TormentaDataset
        y = (torch.log(y + 0.1) - self.min_y) / (self.max_y - self.min_y + 1e-8)
        return X, y


_cache, _archivos = {}, {}


def datasets(n):
    """(train, val) con los primeros n canales."""
    if n not in _cache:
        res = []
        for split in ("train", "val"):
            d = TormentaDatasetN(os.path.join(DATASET_DIR, split), os.path.join(DATASET_DIR, "stats.npz"), n,
                                 archivos=_archivos.get(split))
            _archivos.setdefault(split, d.files)
            res.append(d)
        tr, va = res
        sub = int(os.environ.get("SUBSET", 0))
        if sub:
            tr, va = Subset(tr, range(sub)), Subset(va, range(max(sub // 4, 1)))
        _cache[n] = (tr, va)
    return _cache[n]


def base(ds):
    return getattr(ds, "dataset", ds)


# desnormalizar_y no depende de n (y y sus extremos son los mismos para cualquier cantidad de canales)
desnormalizar_y = base(datasets(N_CANALES_DATASET)[1]).desnormalizar_y
print(f"[datos_t16] {DATASET_DIR} | {N_CANALES_DATASET} canales | train {len(datasets(N_CANALES_DATASET)[0])} "
      f"| val {len(datasets(N_CANALES_DATASET)[1])} | NUM_WORKERS_DL={NUM_WORKERS_DL}", flush=True)


def loader_kwargs():
    if NUM_WORKERS_DL > 0:
        return dict(num_workers=NUM_WORKERS_DL, persistent_workers=False, prefetch_factor=2, pin_memory=False)
    return dict(num_workers=0, pin_memory=False)
