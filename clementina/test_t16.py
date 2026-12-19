"""Chequeo (pocos minutos) antes de lanzar los workers de una optimización de 16 minutos:
  1. dataset: cantidad de canales, muestras (8999 / 2271 salvo SUBSET), LIGHTDENS <= 150;
  2. k8: los primeros 9 canales (k = 2) son idénticos al dataset temporal de 9 canales (si está en DIR_TEMPORAL);
     t7t8: X(t) - X(t-7) = Δ1 + ... + Δ7 y X(t-7) - X(t-8) = Δ8 contra el k8 (si está);
  3. tiempo de carga de una muestra (con los canales que usa el peor caso);
  4. pasos de entrenamiento con el peor caso (TEST_ARQ=med: 3 niveles, 64 filtros, kernels 5/3/3 y todos los canales
     -> Etapa A; si no, la arquitectura y k del json -> Etapa B) y lote TEST_BATCH: memoria, pérdida y gradientes finitos.
    EXPERIMENTO=... ZE_AFFINITY_MASK=0 python test_t16.py
Código de salida 0 si todo bien, 1 si algo falla."""
import os, sys, math, json, time, faulthandler
import numpy as np
import torch
faulthandler.dump_traceback_later(int(os.environ.get("TEST_DUMP_S", 600)), repeat=False, exit=False)

from exp_t16 import EXP, PERDIDA, KVAR, K_MAX, DATASET_DIR, N_CANALES_DATASET, ARQ_JSON, n_canales
from datos_t16 import datasets, desnormalizar_y, base
from modelo import UNet_WRF

dev = torch.device(os.environ.get("DEVICE", "xpu"))
B = int(os.environ.get("TEST_BATCH", 16))
SUBSET = int(os.environ.get("SUBSET", 0))
fallas = []


def chequear(nombre, ok, detalle=""):
    print(f"  {'OK   ' if ok else 'FALLA'} {nombre} {detalle}", flush=True)
    if not ok:
        fallas.append(nombre)


print(f"[test_t16] {EXP} | torch {torch.__version__} | device {dev} | batch {B} | dataset {DATASET_DIR}", flush=True)

# 1) dataset
tr, va = datasets(N_CANALES_DATASET)
chequear(f"dataset de {N_CANALES_DATASET} canales", tuple(tr[0][0].shape) == (N_CANALES_DATASET, 297, 297),
         f"{tuple(tr[0][0].shape)}")
if not SUBSET:
    chequear("8999 muestras de train y 2271 de val", (len(tr), len(va)) == (8999, 2271), f"({len(tr)}, {len(va)})")
mx = max(float(desnormalizar_y(va[int(i)][1]).max()) for i in np.linspace(0, len(va) - 1, min(40, len(va))).astype(int))
chequear("LIGHTDENS de validación restringido a 150", mx <= 150.5, f"(máximo en 40 muestras: {mx:.2f})")
x0 = tr[0][0]
chequear("entrada normalizada en [0, 1] (muestra 0)", float(x0.min()) >= -1e-6 and float(x0.max()) <= 1 + 1e-6,
         f"[{float(x0.min()):.3f}, {float(x0.max()):.3f}]")

# 2) consistencia con los otros datasets
DIR_TEMPORAL = os.path.expanduser(os.environ.get("DIR_TEMPORAL", "~/data/dataset_Camilo_temporal"))
DIR_K8 = os.path.expanduser(os.environ.get("DIR_K8", "~/data/dataset_temporal_k8"))
archivos = base(tr).files
muestra = [archivos[int(i)] for i in np.linspace(0, len(archivos) - 1, 3).astype(int)]
if KVAR and os.path.isdir(DIR_TEMPORAL):
    st, sk = np.load(os.path.join(DIR_TEMPORAL, "stats.npz")), np.load(os.path.join(DATASET_DIR, "stats.npz"))
    iguales = all(np.allclose(np.load(f)["X"][:9], np.load(os.path.join(DIR_TEMPORAL, "train", os.path.basename(f)))["X"],
                              atol=1e-5) for f in muestra)
    iguales_st = np.allclose(st["min_X"], sk["min_X"][:9]) and np.allclose(st["max_X"], sk["max_X"][:9])
    chequear("k = 2 reproduce el dataset temporal (X crudo y extremos de normalización)", iguales and iguales_st)
elif not KVAR and os.path.isdir(DIR_K8):
    ok = True
    for f in muestra:
        a, b = np.load(os.path.join(DIR_K8, "train", os.path.basename(f)))["X"], np.load(f)["X"]
        ok &= np.allclose(b[:3], a[:3], atol=1e-5) and np.allclose(b[3:6], a[3:24].reshape(7, 3, 297, 297).sum(0), atol=1e-3) \
              and np.allclose(b[6:9], a[24:27], atol=1e-5)
    chequear("t7t8 = (X(t), Δ1+...+Δ7, Δ8) del dataset k8", ok)
else:
    print("  (sin el otro dataset en este equipo: se saltea el chequeo cruzado)", flush=True)

# 3) tiempo de carga
t0 = time.time()
n_med = min(16, len(tr))
for i in range(n_med):
    tr[i]
dt = (time.time() - t0) / n_med
print(f"  carga: {dt * 1000:.0f} ms por muestra ({N_CANALES_DATASET} canales) -> ~{dt * len(tr) / 60:.1f} min por época "
      f"solo leyendo train (con NUM_WORKERS_DL=0)", flush=True)

# 4) pasos de entrenamiento con el peor caso
try:
    if os.environ.get("TEST_ARQ", "") == "med":
        ARQ, k = dict(n_niveles=3, n_filtros_base=64, kernel_sizes=[5, 3, 3], dropout_ps=[0.1, 0.1, 0.1]), (K_MAX if KVAR else None)
    else:
        j = json.load(open(ARQ_JSON))
        ARQ, k = j["arq"], j["k"]
    n = n_canales(k)
    print(f"  arquitectura de prueba: {ARQ} | k={k} | {n} canales", flush=True)
    trn, _ = datasets(n)
    x = torch.stack([trn[i % len(trn)][0] for i in range(B)]).to(dev)
    y = torch.stack([trn[i % len(trn)][1] for i in range(B)]).to(dev)
    torch.manual_seed(0)
    modelo = UNet_WRF(in_channels=n, **ARQ).to(dev)
    if PERDIDA == "comb":
        from perdida_comb import CombV21
        cr = CombV21(desnormalizar_y, peso_positivo=17.53, max_prob=0.9, epocas_para_max_prob=1, pasos_por_epoca=2)
        opt = torch.optim.Adam(modelo.parameters(), lr=1e-4)
        paso = lambda: cr(modelo(x), y)
    else:
        from facl_oficial import RandomScheduling
        cr = RandomScheduling(6, 1, const_ratio=0.1)
        opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
        paso = lambda: cr(modelo(x).unsqueeze(1), y.unsqueeze(1))
    for _ in range(6):
        opt.zero_grad()
        loss = paso()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1e9)
        opt.step()
        if not (math.isfinite(loss.item()) and math.isfinite(float(gn))):
            raise RuntimeError(f"pérdida o gradiente no finitos ({loss.item()}, {float(gn)})")
    extra = ""
    if dev.type == "xpu":
        torch.xpu.synchronize()
        pico = getattr(torch.xpu, "max_memory_allocated", None)
        extra = f", pico de memoria {pico() / 2**30:.1f} GiB" if pico else ""
    chequear(f"entrenamiento con batch {B} entra en memoria; pérdida y gradientes finitos", True,
             f"({sum(p.numel() for p in modelo.parameters()):,} parámetros{extra})")
except Exception as e:
    chequear(f"entrenamiento con batch {B}", False, f"({type(e).__name__}: {e})")

if fallas:
    print(f"[test_t16] FALLARON {len(fallas)} chequeos: {fallas}", flush=True)
    sys.exit(1)
print("[test_t16] TODO OK", flush=True)
