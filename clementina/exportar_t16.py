"""Junta en un .tar lo que hace falta para evaluar en Serafin los ensayos elegidos de una optimización de 16 minutos.
    cd ~/lightning && EXPERIMENTO=comb_kvar python exportar_t16.py                  # los 3 mejores de la Etapa B
    cd ~/lightning && EXPERIMENTO=comb_kvar python exportar_t16.py --trials 12 40   # ensayos elegidos a mano
    cd ~/lightning && EXPERIMENTO=comb_kvar python exportar_t16.py --top 5 --etapa B
Deja export_t16_<EXPERIMENTO>.tar con la misma estructura que se usa en Serafin (se descomprime en Trabajo_Final/):
    modelos/etapa_B_t16_<EXP>/trial_XXXX/   best.pt, last.pt, curva.csv (y best_csi.pt / best_fss.pt en la FACL oficial)
    estudios/optuna_etapa_{A,B}_t16_<EXP>.log, estudios/arq_t16_<EXP>.json
    estudios/resumen_etapa_B_t16_<EXP>.csv  (todos los ensayos, si ya corriste resumen_t16.py)
No incluye resume.pt (estado del optimizador, no hace falta para evaluar). La Etapa A de la FACL oficial no guarda pesos.
"""
import os, sys, tarfile, argparse
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from exp_t16 import EXP, PERDIDA, rutas, ARQ_JSON
optuna.logging.set_verbosity(optuna.logging.WARNING)

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, nargs="*", default=None)
ap.add_argument("--top", type=int, default=3, help="sin --trials: los N mejores por la validación")
ap.add_argument("--etapa", default="B")
args = ap.parse_args()
ETAPA = args.etapa.upper()
if ETAPA == "A" and PERDIDA == "ofi":
    sys.exit("La Etapa A de la FACL oficial no guarda pesos: exportá ensayos de la Etapa B.")

R = rutas(ETAPA)
s = optuna.load_study(study_name=R["study"], storage=JournalStorage(JournalFileBackend(R["journal"])))
ok = sorted([t for t in s.get_trials(deepcopy=False) if t.state.name == "COMPLETE"], key=lambda t: t.value)
elegidos = [t for t in ok if t.number in args.trials] if args.trials else ok[:args.top]
if args.trials and len(elegidos) < len(args.trials):
    print("AVISO: no están COMPLETE:", sorted(set(args.trials) - {t.number for t in elegidos}))

salida = f"export_t16_{EXP}.tar"
SUBDIR = f"modelos/etapa_{ETAPA}_t16_{EXP}"
with tarfile.open(salida, "w") as tar:
    for t in elegidos:
        carpeta = os.path.join(R["dir"], f"trial_{int(t.user_attrs.get('dir_id', t.number)):04d}")
        nombre_dir = f"trial_{t.number:04d}"        # en Serafin la carpeta lleva el número del ensayo
        archivos = [f for f in ("best.pt", "last.pt", "best_csi.pt", "best_fss.pt", "curva.csv")
                    if os.path.exists(os.path.join(carpeta, f))]
        for f in archivos:
            tar.add(os.path.join(carpeta, f), arcname=f"{SUBDIR}/{nombre_dir}/{f}")
        u = t.user_attrs
        print(f"#{t.number:4d} val {t.value:.5g} (ép {u.get('mejor_epoca')}) | CSI máx {u.get('csi_media_mejor', float('nan')):.4f} "
              f"| FSS máx {u.get('fss_u15_v3_mejor', float('nan')):.4f} | {t.params} | {archivos}")
    for e in ("A", "B"):
        j = rutas(e)["journal"]
        if os.path.exists(j):
            tar.add(j, arcname=f"estudios/{os.path.basename(j)}")
        csvr = f"resumen_etapa_{e}_t16_{EXP}.csv"
        if os.path.exists(csvr):
            tar.add(csvr, arcname=f"estudios/{csvr}")
    if os.path.exists(ARQ_JSON):
        tar.add(ARQ_JSON, arcname=f"estudios/{os.path.basename(ARQ_JSON)}")
print(f"\n{salida}: {os.path.getsize(salida) / 1e6:.0f} MB ({len(elegidos)} ensayos). Descomprimir en Serafin dentro de "
      f"Trabajo_Final/:  tar -xf {salida}")
