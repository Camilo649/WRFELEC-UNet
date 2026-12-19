"""[16 minutos] Resumen de una etapa de una optimización temporal (EXPERIMENTO=comb_t7t8|comb_kvar|ofi_t7t8|ofi_kvar), listo para armar las tablas de la monografía (formato de las
Tablas 5.6 / 5.7 / 5.8 / 5.9) y un CSV con todos los ensayos (como resumen_etapa_B_temporal.csv).
    conda activate torch_xpu && cd ~/lightning && EXPERIMENTO=comb_kvar ETAPA=A python resumen_t16.py
Escribe resumen_etapa_{A,B}_t16_<EXPERIMENTO>.csv y lo imprime todo por pantalla. (La Etapa A de la FACL oficial no
guarda curva.csv: ahí las columnas por época quedan vacías.)"""
import os, csv, json
import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)

from exp_t16 import EXP, rutas
ETAPA = os.environ.get("ETAPA", "B").upper()
_R = rutas(ETAPA)
STUDY, LOG, DIR = _R["study"], _R["journal"], _R["dir"]
OUT = f"resumen_etapa_{ETAPA}_t16_{EXP}.csv"

s = optuna.load_study(study_name=STUDY, storage=JournalStorage(JournalFileBackend(LOG)))
tr = s.get_trials(deepcopy=False)
cuenta = {k: sum(t.state.name == k for t in tr) for k in ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")}
print(f"Estudio {STUDY} | {len(tr)} ensayos registrados: {cuenta}")
pod = [t for t in tr if t.state.name == "PRUNED"]
print(f"  podados: {sum('oom' in t.user_attrs for t in pod)} por OOM, {sum('nan_en_epoca' in t.user_attrs for t in pod)} por pérdida NaN, "
      f"{sum('nan_val_en_epoca' in t.user_attrs for t in pod)} por val NaN, {sum(not any(k in t.user_attrs for k in ('oom','nan_en_epoca','nan_val_en_epoca')) for t in pod)} por MedianPruner")

def curva(t):
    d = int(t.user_attrs.get("dir_id", t.number))
    p = os.path.join(DIR, f"trial_{d:04d}", "curva.csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

filas, nombres_p, nombres_u = [], sorted({k for t in tr for k in t.params}), sorted({k for t in tr for k in t.user_attrs})
for t in tr:
    c = curva(t)
    f = dict(number=t.number, state=t.state.name, value=t.value, datetime_start=t.datetime_start, datetime_complete=t.datetime_complete,
             duracion_h=(t.datetime_complete - t.datetime_start).total_seconds() / 3600 if t.datetime_complete and t.datetime_start else None)
    f.update({f"params_{k}": t.params.get(k) for k in nombres_p})
    f.update({f"user_attrs_{k}": t.user_attrs.get(k) for k in nombres_u})
    if c:
        v = [float(r["val_loss"]) for r in c]
        f.update(epocas_hechas=len(c), mejor_ep=int(np.argmin(v)) + 1, val_min=min(v), val_ult=v[-1],
                 min_por_epoca=np.mean([float(r["seg_epoca"]) for r in c]) / 60,
                 csi_ult=float(c[-1]["csi_media"]), fss_ult=float(c[-1]["fss_u15_v3"]),
                 csi_max=max(float(r["csi_media"]) for r in c), fss_max=max(float(r["fss_u15_v3"]) for r in c))
    filas.append(f)
cols = list(dict.fromkeys(k for f in filas for k in f))
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(filas)
print(f"CSV: {OUT}")

ok = sorted([t for t in tr if t.state.name == "COMPLETE" and t.value is not None and np.isfinite(t.value)], key=lambda t: t.value)
if ok:
    horas = sum(t.user_attrs.get("tiempo_trial_seg", 0) for t in ok) / 3600
    print(f"\nCómputo en los ensayos completados: {horas:.1f} h ({horas * 60 / len(ok):.1f} min en promedio por ensayo)")
    ini = min(t.datetime_start for t in tr if t.datetime_start); fin = max(t.datetime_complete for t in tr if t.datetime_complete)
    print(f"Reloj: del {ini:%Y-%m-%d %H:%M} al {fin:%Y-%m-%d %H:%M} ({(fin - ini).total_seconds() / 3600:.1f} h)")
    b = ok[0]; c = curva(b)
    print(f"\nMejor ensayo: #{b.number} | val = {b.value:.5g} en la época {b.user_attrs.get('mejor_epoca')} "
          f"(de {len(c)} entrenadas) | {b.user_attrs.get('n_parametros'):,} parámetros | "
          f"{np.mean([float(r['seg_epoca']) for r in c]) / 60:.1f} min por época" if c else
          f"\nMejor ensayo: #{b.number} | val = {b.value:.5g} en la época {b.user_attrs.get('mejor_epoca')} | "
          f"{b.user_attrs.get('n_parametros', 0):,} parámetros | {b.user_attrs.get('tiempo_trial_seg', 0) / 3600:.1f} h")
    print("  params:", json.dumps(b.params, indent=None))
    print("\nTop 5:")
    for t in ok[:5]:
        print(f"  #{t.number:3d} {t.value:.5g} (ép {t.user_attrs.get('mejor_epoca')}) | CSI máx {t.user_attrs.get('csi_media_mejor', float('nan')):.4f} "
              f"| FSS máx {t.user_attrs.get('fss_u15_v3_mejor', float('nan')):.4f} | {t.params}")
    try:
        from optuna.importance import FanovaImportanceEvaluator
        imp = optuna.importance.get_param_importances(s, evaluator=FanovaImportanceEvaluator(seed=42))
        print("\nImportancia (fANOVA, seed 42; frágil con pocos ensayos):", {k: round(float(v), 4) for k, v in imp.items()})
    except Exception as e:
        print("\nNo se pudo calcular la importancia:", e)
else:
    print("Todavía no hay ensayos completados.")
