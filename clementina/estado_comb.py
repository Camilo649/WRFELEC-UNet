"""Estado de las etapas de la Comb: jobs, conteo, top 5 y avance de los que corren.
   conda activate torch_xpu && cd ~/lightning && ETAPA=A python estado_comb.py   (o ETAPA=B)"""
import os, subprocess
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)
ETAPA = os.environ.get("ETAPA", "B").upper()
STUDY = os.environ.get("STUDY_NAME", f"etapa_{ETAPA}_Ext_Clip_Comb_V21")
LOG = os.environ.get("JOURNAL", f"estudios/optuna_etapa_{ETAPA}_comb.log")
DIR = os.environ.get("DIR_COMB", os.path.expanduser(f"~/lightning/etapa_{ETAPA}_comb"))
print(subprocess.run(["squeue", "-u", os.environ.get("USER", "jruiz"), "-o", "%.10i %.14j %.8T %.12M %.20E %R"],
                     capture_output=True, text=True).stdout)
s = optuna.load_study(study_name=STUDY, storage=JournalStorage(JournalFileBackend(LOG)))
tr = s.get_trials(deepcopy=False)
print({k: sum(t.state.name == k for t in tr) for k in ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")})
def fmt(t):
    p = t.params
    if ETAPA == "A":
        n = p.get("n_niveles", 0)
        return (f"{n} niv, {p.get('n_filtros_base')} filt, k={[p.get(f'kernel_{i}') for i in range(n)]}, "
                f"drop={[round(p.get(f'dropout_{i}', 0), 3) for i in range(n)]}")
    return (f"lr={p.get('lr', float('nan')):.2e} b={p.get('batch_size')} "
            f"maxp={p.get('max_prob', float('nan')):.2f} max_norm={p.get('max_norm', float('nan')):.0f}")
ok = sorted([t for t in tr if t.state.name == "COMPLETE"], key=lambda t: t.value)[:5]
print("\nTop 5 (mínimo de la validación híbrida):")
for t in ok:
    u = t.user_attrs
    print(f"  #{t.number:3d} {t.value:.5f} (ép {u.get('mejor_epoca')}) final={u.get('val_final', float('nan')):.5f} "
          f"| CSI máx {u.get('csi_media_mejor', float('nan')):.4f} | FSS máx {u.get('fss_u15_v3_mejor', float('nan')):.4f} | {fmt(t)}")
print("\nEn curso:")
for t in tr:
    if t.state.name in ("RUNNING", "WAITING"):
        d = int(t.user_attrs.get("dir_id", t.number))
        ruta = os.path.join(DIR, f"trial_{d:04d}", "curva.csv")
        hechas = sum(1 for _ in open(ruta)) - 1 if os.path.exists(ruta) else 0
        print(f"  #{t.number:3d} {t.state.name:7s} | épocas {hechas}/{30 if ETAPA == 'A' else 150} | {fmt(t)}")
