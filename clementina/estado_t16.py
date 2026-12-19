"""Estado de una etapa de una optimización de 16 minutos: jobs, conteo, top 5 y avance de los que corren.
   conda activate torch_xpu && cd ~/lightning && EXPERIMENTO=comb_kvar ETAPA=A python estado_t16.py
   (sin EXPERIMENTO: un renglón por experimento y etapa con el conteo)"""
import os, sys, subprocess
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)
try:
    print(subprocess.run(["squeue", "-u", os.environ.get("USER", "jruiz"), "-o", "%.10i %.14j %.8T %.12M %.20E %R"],
                         capture_output=True, text=True).stdout)
except FileNotFoundError:
    pass
ESTADOS = ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")

if not os.environ.get("EXPERIMENTO"):
    for e in ("comb_t7t8", "comb_kvar", "ofi_t7t8", "ofi_kvar"):
        for et in ("A", "B"):
            r = subprocess.run([sys.executable, "-c",
                "import os,optuna;optuna.logging.set_verbosity(optuna.logging.WARNING);"
                "from optuna.storages import JournalStorage;from optuna.storages.journal import JournalFileBackend;"
                "from exp_t16 import rutas;R=rutas(os.environ['ETAPA']);"
                "s=optuna.load_study(study_name=R['study'],storage=JournalStorage(JournalFileBackend(R['journal'])));"
                "tr=s.get_trials(deepcopy=False);ok=[t for t in tr if t.state.name=='COMPLETE'];"
                f"print({{k:sum(t.state.name==k for t in tr) for k in {ESTADOS}}}, '| mejor', min((t.value for t in ok), default=None))"],
                capture_output=True, text=True, env=dict(os.environ, EXPERIMENTO=e, ETAPA=et))
            print(f"{e:10s} {et}: {r.stdout.strip() or 'sin estudio todavía'}")
    sys.exit(0)

from exp_t16 import EXP, PERDIDA, rutas
ETAPA = os.environ.get("ETAPA", "B").upper()
R = rutas(ETAPA)
s = optuna.load_study(study_name=R["study"], storage=JournalStorage(JournalFileBackend(R["journal"])))
tr = s.get_trials(deepcopy=False)
print(f"{EXP} | Etapa {ETAPA} | {R['study']}")
print({k: sum(t.state.name == k for t in tr) for k in ESTADOS})


def fmt(t):
    return ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in t.params.items())


def epocas_totales(t):
    if PERDIDA == "comb":
        return 30 if ETAPA == "A" else 150
    return 50 if ETAPA == "A" else t.params.get("epocas")


ok = sorted([t for t in tr if t.state.name == "COMPLETE"], key=lambda t: t.value)[:5]
print(f"\nTop 5 (mínimo de la validación: {'híbrida' if PERDIDA == 'comb' else 'MAE'}):")
for t in ok:
    u = t.user_attrs
    print(f"  #{t.number:3d} {t.value:.5f} (ép {u.get('mejor_epoca')}) final={u.get('val_final', float('nan')):.5f} "
          f"| CSI máx {u.get('csi_media_mejor', float('nan')):.4f} | FSS máx {u.get('fss_u15_v3_mejor', float('nan')):.4f} | {fmt(t)}")
print("\nEn curso:")
for t in tr:
    if t.state.name in ("RUNNING", "WAITING"):
        d = int(t.user_attrs.get("dir_id", t.number))
        ruta = os.path.join(R["dir"], f"trial_{d:04d}", "curva.csv")
        hechas = sum(1 for _ in open(ruta)) - 1 if os.path.exists(ruta) else "?"
        print(f"  #{t.number:3d} {t.state.name:7s} | épocas {hechas}/{epocas_totales(t)} | {fmt(t)}")
