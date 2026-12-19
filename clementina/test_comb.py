"""Chequeo (pocos minutos) antes de lanzar los workers de la Comb:
  1. la desnormalización del dataset funciona sobre tensores del dispositivo y es diferenciable (el WMSE la usa);
  2. el dataset es el Ext Clip: 3 canales y LIGHTDENS desnormalizado <= 150;
  3. CombV21: Q(t) (código del notebook y de la monografía), WMSE a mano, y la validación acumulada por lotes = validación sobre todo el conjunto;
  4. un paso de entrenamiento con la arquitectura más pesada que va a correr (TEST_ARQ=med: 3 niveles, 64 filtros,
     kernels 5/3/3 -> Etapa A; si no, la de arq_comb_A.json -> Etapa B) y lote TEST_BATCH (default 16): entra en memoria,
     la pérdida y los gradientes son finitos.
    ZE_AFFINITY_MASK=0 python test_comb.py     |     DEVICE=cpu TEST_BATCH=2 python test_comb.py
Código de salida 0 si todo bien, 1 si algo falla."""
import os, sys, math, json, faulthandler
import numpy as np
import torch
faulthandler.dump_traceback_later(int(os.environ.get("TEST_DUMP_S", 600)), repeat=False, exit=False)

from modelo import UNet_WRF
from perdida_comb import CombV21
from datos import train_dataset, val_dataset, DATASET_DIR

dev = torch.device(os.environ.get("DEVICE", "xpu"))
B = int(os.environ.get("TEST_BATCH", 16))
fallas = []
def chequear(nombre, ok, detalle=""):
    print(f"  {'OK   ' if ok else 'FALLA'} {nombre} {detalle}", flush=True)
    if not ok:
        fallas.append(nombre)

ds = getattr(val_dataset, "dataset", val_dataset)
desnorm = ds.desnormalizar_y
print(f"[test_comb] torch {torch.__version__} | device {dev} | batch {B} | dataset {DATASET_DIR}", flush=True)

# 1) desnormalización
try:
    z = torch.linspace(0, 1, 11, device=dev, requires_grad=True)
    d = desnorm(z)
    ok_t = torch.is_tensor(d) and d.shape == z.shape
    d.sum().backward()
    chequear("desnormalizar_y acepta tensores del dispositivo y es diferenciable", ok_t and z.grad is not None
             and bool(torch.isfinite(z.grad).all()), f"(0 -> {d[0].item():.3g}, 1 -> {d[-1].item():.3g})")
except Exception as e:
    chequear("desnormalizar_y acepta tensores del dispositivo y es diferenciable", False, f"({type(e).__name__}: {e})")

# 2) dataset
n_ch = int(np.load(os.path.join(DATASET_DIR, "stats.npz"))["min_X"].shape[0])
chequear("dataset de 3 canales", n_ch == 3, f"({n_ch})")
mx = 0.0
for i in np.linspace(0, len(val_dataset) - 1, min(60, len(val_dataset))).astype(int):
    mx = max(mx, float(desnorm(torch.as_tensor(val_dataset[int(i)][1]).float()).max()))
chequear("LIGHTDENS de validación restringido a 150", mx <= 150.5, f"(máximo en 60 muestras: {mx:.2f}; train {len(train_dataset)}, val {len(val_dataset)} muestras)")

# 3) pérdida (réplica de HybridFourierLossV2 del notebook)
g = torch.Generator().manual_seed(0)
mk = lambda **kw: CombV21(desnorm, peso_positivo=10.0, max_prob=0.7, epocas_para_max_prob=10, pasos_por_epoca=10, **kw)
crit = mk()
# código del notebook: Q = min{t*slope*(max-min), max}, slope = max/(E*pasos) -> llega a max_prob en E/max_prob épocas
chequear("Q(t) del notebook (llega a MAX_PROB a las E/MAX_PROB épocas)", abs(crit.prob_wmse(0)) < 1e-12
         and abs(crit.prob_wmse(100) - 0.49) < 1e-9 and abs(crit.prob_wmse(1000) - 0.7) < 1e-9
         and abs(crit.prob_wmse(100 / 0.7) - 0.7) < 1e-6)
ex = mk(rampa_exacta=True)
chequear("Q(t) de la monografía con rampa_exacta (llega a las E épocas)", abs(ex.prob_wmse(100) - 0.7) < 1e-9 and abs(ex.prob_wmse(50) - 0.35) < 1e-9)
y = ((torch.rand(4, 1, 297, 297, generator=g) > 0.97).float() * torch.rand(4, 1, 297, 297, generator=g))
p = (y + 0.05 * torch.randn(y.shape, generator=g)).clamp(0, 1)
pd, yd = desnorm(p), desnorm(y)
w = torch.where(yd > 0, torch.tensor(10.0), torch.tensor(1.0))
ref_wmse = float((w * (pd - yd) ** 2).mean())
chequear("WMSE = media de w (p - y)^2 sobre los valores desnormalizados", math.isclose(crit.wmse(p, y).item(), ref_wmse, rel_tol=1e-4))
crit.val_reset()
for k in range(0, 4, 2):
    crit.val_acumular(p[k:k + 2], y[k:k + 2])
val = crit.val_resultado()
una_vez = float(crit(p, y, mode="val"))
chequear("val híbrida acumulada por lotes = val sobre todo el conjunto", math.isclose(val, una_vez, rel_tol=1e-4), f"({val:.6f} vs {una_vez:.6f})")
chequear("val_wmse acumulado = WMSE sobre todo el conjunto", math.isclose(crit.val_wmse, ref_wmse, rel_tol=1e-4))
terms = []
c2 = mk(); c2.step = 10
q = c2.prob_wmse()
np.random.seed(0)
for _ in range(600):
    c2(p, y); c2.step = 10; terms.append(c2.ultimo_termino)
fw, ffal = terms.count("WMSE") / 600, terms.count("FAL") / 600
chequear(f"frecuencias WMSE/FAL/FCL ~ Q, (1-Q)/2, (1-Q)/2 con Q={q:.3f}", abs(fw - q) < 0.06 and abs(ffal - (1 - q) / 2) < 0.06,
         f"(WMSE {fw:.2f}, FAL {ffal:.2f}, FCL {1-fw-ffal:.2f})")

# 4) paso de entrenamiento
try:
    if os.environ.get("TEST_ARQ", "") == "max":
        ARQ = dict(n_niveles=4, n_filtros_base=64, kernel_sizes=[7, 7, 7, 7], dropout_ps=[0.1] * 4)
    elif os.environ.get("TEST_ARQ", "") == "med":      # Etapa A: la arquitectura de la Comb V2 (ensayo 47)
        ARQ = dict(n_niveles=3, n_filtros_base=64, kernel_sizes=[5, 3, 3], dropout_ps=[0.1, 0.1, 0.1])
    else:
        ARQ = json.load(open(os.environ.get("ARQ_JSON", os.path.expanduser("~/lightning/estudios/arq_comb_A.json"))))["arq"]
    print(f"  arquitectura de prueba: {ARQ}", flush=True)
    torch.manual_seed(0)
    modelo = UNet_WRF(in_channels=3, **ARQ).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-4)
    cr = CombV21(desnorm, peso_positivo=20.0, max_prob=0.9, epocas_para_max_prob=1, pasos_por_epoca=2)
    x = torch.rand(B, 3, 297, 297, generator=g).to(dev)
    yy = ((torch.rand(B, 1, 297, 297, generator=g) > 0.97).float() * torch.rand(B, 1, 297, 297, generator=g)).to(dev)
    terminos = set()
    for _ in range(6):                               # en 6 pasos con Q alto se prueba al menos el WMSE y un término de Fourier
        opt.zero_grad()
        loss = cr(modelo(x), yy)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1000.0)
        opt.step()
        terminos.add(cr.ultimo_termino)
        if not (math.isfinite(loss.item()) and math.isfinite(float(gn))):
            raise RuntimeError(f"pérdida o gradiente no finitos ({cr.ultimo_termino}: {loss.item()}, {float(gn)})")
    extra = ""
    if dev.type == "xpu":
        torch.xpu.synchronize()
        pico = getattr(torch.xpu, "max_memory_allocated", None)
        extra = f", pico de memoria {pico() / 2**30:.1f} GiB" if pico else ""
    chequear(f"entrenamiento con batch {B} entra en memoria; pérdida y gradientes finitos", True,
             f"(términos usados {sorted(terminos)}, {sum(p.numel() for p in modelo.parameters()):,} parámetros{extra})")
except Exception as e:
    chequear(f"entrenamiento con batch {B}", False, f"({type(e).__name__}: {e})")

if fallas:
    print(f"[test_comb] FALLARON {len(fallas)} chequeos: {fallas}", flush=True)
    sys.exit(1)
print("[test_comb] TODO OK", flush=True)
