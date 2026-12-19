"""Lee el journal de la Etapa A de un experimento y deja la arquitectura (y k, en *_kvar) para su Etapa B en
estudios/arq_t16_<EXPERIMENTO>.json. Regla (la de la Comb V2 y la de la FACL oficial con el #118): la del mejor ensayo
completado, con los dropouts redondeados a 2 decimales. Si el json ya existe no se pisa (los dos jobs B lo comparten);
--forzar lo reescribe.      EXPERIMENTO=... python arq_desde_A_t16.py [--forzar]"""
import os, sys, json
import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from exp_t16 import EXP, PERDIDA, KVAR, rutas_A, ARQ_JSON, n_canales
optuna.logging.set_verbosity(optuna.logging.WARNING)

RA = rutas_A()
MIN_COMPLETOS = int(os.environ.get("MIN_COMPLETOS_A", 5))

if os.path.exists(ARQ_JSON) and "--forzar" not in sys.argv:
    try:
        j = json.load(open(ARQ_JSON))
        print(f"{ARQ_JSON} ya existe: arq={j['arq']} k={j['k']}"); sys.exit(0)
    except (ValueError, KeyError):
        print(f"{ARQ_JSON} existe pero no se pudo leer (¿lo está escribiendo el otro job?): se recalcula", file=sys.stderr)
if not os.path.exists(RA["journal"]):
    print(f"ERROR: no existe el journal de la Etapa A ({RA['journal']})", file=sys.stderr); sys.exit(1)
s = optuna.load_study(study_name=RA["study"], storage=JournalStorage(JournalFileBackend(RA["journal"])))
ok = sorted([t for t in s.get_trials(deepcopy=False) if t.state.name == "COMPLETE" and t.value is not None
             and np.isfinite(t.value)], key=lambda t: t.value)
if len(ok) < MIN_COMPLETOS:
    print(f"ERROR: la Etapa A de {EXP} tiene solo {len(ok)} ensayos completados (mínimo {MIN_COMPLETOS}).",
          file=sys.stderr); sys.exit(1)

mejor = ok[0]
p = mejor.params
if PERDIDA == "comb":          # nombres de objetivo_comb(_t16).py
    n = p["n_niveles"]
    kern, drop = [p[f"kernel_{i}"] for i in range(n)], [p[f"dropout_{i}"] for i in range(n)]
else:                          # nombres de objetivo_A_oficial(_ofi_t16).py (3 niveles fijos)
    n = 3
    kern, drop = [p[f"kernel_nivel_{i}"] for i in range(n)], [p[f"dropout_nivel_{i}"] for i in range(n)]
arq = dict(n_niveles=n, n_filtros_base=p["n_filtros_base"], kernel_sizes=kern,
           dropout_ps=[round(float(d), 2) for d in drop])
k = int(p["k"]) if KVAR else None
info = dict(experimento=EXP, arq=arq, k=k, n_canales=n_canales(k), mejor_trial=mejor.number, mejor_val=mejor.value,
            dropout_del_mejor=drop, completados=len(ok), estudio_A=RA["study"])
os.makedirs(os.path.dirname(ARQ_JSON) or ".", exist_ok=True)
tmp = f"{ARQ_JSON}.tmp.{os.getpid()}"
json.dump(info, open(tmp, "w"), indent=2)
os.replace(tmp, ARQ_JSON)       # atómico: los dos jobs B arrancan a la vez
print(json.dumps(info, indent=2))
