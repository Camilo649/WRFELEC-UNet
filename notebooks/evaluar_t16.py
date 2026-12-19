#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EVALUACIÓN COMPLETA DE LAS CUATRO OPTIMIZACIONES DE 16 MINUTOS (Serafin)

Para cada experimento (comb_t7t8, comb_kvar, ofi_t7t8, ofi_kvar) toma el mejor ensayo de la Etapa B (pesos de su
mejor época, best.pt) y le hace los mismos análisis que a los modelos de la monografía. No reimplementa las
funciones de las notebooks: las LEE de las notebooks de Serafin y las ejecuta tal cual. Usa:
  - Entrenamiento_Temp_Ext_Clip_U-Net_FACL.ipynb: importaciones, semilla, UNet_WRF, colormap y la celda de funciones
    de resultados (para los dos modelos con la FACL oficial);
  - Entrenamiento_Ext_Clip_U-Net_Comb_V2.1.ipynb: la celda de funciones de resultados (rótulos de la Comb V2.1) y
    CombV21 (para recalcular su pérdida de validación);
  - Entrenamiento_Ext_Clip_U-Net_FACL.ipynb: graficar_importancia.

Pasos por modelo (cada uno se puede pedir por separado con --pasos):
  entrenamiento  resumen, historial (../modelos/historial_<modelo>.txt) y curva de error
  metricas       evaluar_dataset + MSE/RMSE/MAE/POD/FAR/CSI/SSIM por paso de tiempo, SSIM con 5 ventanas, R2 completo
                 y sin bordes, matriz de FSS (CSV en ../results/<modelo>/, como la Comb V2.1)
  figuras        distribución de columnas (total y por tormenta), los 3 picos de error y una reconstrucción al azar
  animaciones    GIF de cada tormenta de validación, con la función de la notebook; las tormentas se animan en
                 paralelo (--procesos-animacion; los GIF son idénticos píxel a píxel; --sin-animaciones lo saltea)
  predicciones   estimaciones redondeadas de las 2.271 muestras (uint8), para el comparativo
  campo          campo receptivo efectivo (100 muestras x 20 píxeles, r50 y r90, como la Tabla 6.4)
  costo          tiempo de inferencia y memoria (como la Tabla 6.5)
  pfi            importancia por permutación (R = 100; dentro de cada lote, o entre todas las muestras con --pfi-global);
                 SOLO para los experimentos que se pasen con --pfi (se aplica al mejor modelo de la etapa)
  reunir         junta todo en ../resultados_<modelo>/ y ../resultados_<modelo>.zip (misma estructura que results/)
Al final, el comparativo (CPU, sobre las estimaciones guardadas) arma con las definiciones del Capítulo 6 las tablas
de la monografía para los modelos nuevos y, si encuentra resultados_validacion*.npz, también para los tres anteriores:
métricas totales y por tormenta (Tablas 6.1 y 6.2), FSS con todos los umbrales y vecindarios (Figura 6.1), CSI por paso
de tiempo (Figura 6.2), distribución de columnas y cocientes de sumas (Figura 6.3), núcleos (Tabla 6.3), campo efectivo
(Tabla 6.4), costo (Tabla 6.5) y la importancia por permutación. Todo queda en ../resultados_t16/comparativo/.

Uso: desde Trabajo_Final/notebooks, con el mismo Python que el kernel de las notebooks (tiene que poder importar wrf,
cartopy y optuna). Cada paso terminado deja una marca: si se corta, se vuelve a correr el mismo comando y sigue.
    nohup python evaluar_t16.py > evaluar_t16.log 2>&1 &                 # todo, los 4 modelos
    nohup python evaluar_t16.py --pfi ofi_kvar > evaluar_t16.log 2>&1 &  # además la PFI de ese modelo
    python evaluar_t16.py --exp ofi_kvar --pasos metricas figuras         # algunos pasos de un modelo
    python evaluar_t16.py --solo-comparativo                              # solo las tablas (sin GPU)
    python evaluar_t16.py --exp comb_kvar --rehacer --pasos metricas      # rehacer un paso ya hecho
Entradas (las deja exportar_t16.py; se descomprime export_t16_<EXP>.tar en Trabajo_Final/):
    ../modelos/etapa_B_t16_<EXP>/trial_XXXX/{best.pt,curva.csv}, ../estudios/optuna_etapa_B_t16_<EXP>.log,
    ../estudios/arq_t16_<EXP>.json, ../dataset_temporal_t7t8 y ../dataset_temporal_k8 (Fase 6 de Datasets.ipynb)
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback

os.environ.setdefault("TQDM_MININTERVAL", "60")       # barras de progreso cada minuto (el log no crece de más)
import matplotlib
matplotlib.use("Agg")
import numpy as np

EXPERIMENTOS = ("comb_t7t8", "comb_kvar", "ofi_t7t8", "ofi_kvar")
NOMBRES = {"comb_t7t8": "Temp t7t8 Ext Clip U-Net Comb V2.1", "comb_kvar": "Temp Ext Clip U-Net Comb V2.1",
           "ofi_t7t8": "Temp t7t8 Ext Clip U-Net FACL oficial", "ofi_kvar": "Temp k8 Ext Clip U-Net FACL oficial"}
ESTUDIOS = {"comb_t7t8": "Temp_t7t8_Ext_Clip_U-Net_Comb_V2.1", "comb_kvar": "Temp_k8_Ext_Clip_U-Net_Comb_V2.1",
            "ofi_t7t8": "Temp_t7t8_Ext_Clip_U-Net_FACL_oficial", "ofi_kvar": "Temp_k8_Ext_Clip_U-Net_FACL_oficial"}
# Modelos de la monografía, si están resultados_validacion*.npz (celdas de resultados del Capítulo 6)
PREVIOS = {"pred_ext_ultima": "Ext Clip U-Net FACL", "pred_comb_clip": "Ext Clip U-Net Comb V2.1",
           "pred_temp": "Temp Ext Clip U-Net FACL"}
PASOS = ("entrenamiento", "metricas", "figuras", "animaciones", "predicciones", "campo", "costo", "pfi", "reunir")
BATCH_VAL_B = 16                  # lote de validación de las Etapas B (Comb y FACL oficial)
W_POS_COMB = 17.53                # w+ fijo de la Comb V2.1 (objetivo_comb_t16.py)
N_VAL = 2271
SALIDA = "../resultados_t16"
PRUEBA = os.environ.get("EVAL_T16_PRUEBA") == "1"     # solo para probar con un conjunto chico

ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--exp", nargs="*", default=list(EXPERIMENTOS), choices=EXPERIMENTOS)
ap.add_argument("--pasos", nargs="*", default=list(PASOS), choices=PASOS)
ap.add_argument("--pfi", nargs="*", default=[], choices=EXPERIMENTOS,
                help="experimentos a los que se les hace la importancia por permutación")
ap.add_argument("--pfi-reps", type=int, default=100)
ap.add_argument("--pfi-global", action="store_true",
                help="permuta cada canal entre TODAS las muestras de validación (no dentro de cada lote de 16); "
                     "carga el conjunto de validación en memoria y guarda en pfi_global.npz / pfi_global.csv")
ap.add_argument("--pfi-lectores", type=int, default=8,
                help="procesos que leen las muestras durante la PFI (mismo orden de lotes: mismos resultados)")
ap.add_argument("--sin-animaciones", action="store_true")
ap.add_argument("--procesos-animacion", type=int, default=0,
                help="tormentas que se animan en paralelo (0 = automático: hasta 4, según los núcleos disponibles)")
ap.add_argument("--_tormenta", default=None, help=argparse.SUPPRESS)      # uso interno: anima solo esa tormenta
ap.add_argument("--animacion-original", action="store_true",
                help="anima con la función de la notebook tal cual (redibuja el mapa en cada cuadro: ~1 s/cuadro)")
ap.add_argument("--rehacer", action="store_true", help="rehace los pasos pedidos aunque ya estén hechos")
ap.add_argument("--solo-comparativo", action="store_true")
ap.add_argument("--sin-comparativo", action="store_true")
ap.add_argument("--trial", type=int, default=None, help="con un solo --exp: otro ensayo en vez del mejor")
ap.add_argument("--ckpt", default="best.pt", help="best.pt (por defecto), last.pt, best_csi.pt o best_fss.pt")
ap.add_argument("--previos", nargs="*",
                default=["resultados_validacion.npz", "resultados_validacion_comb.npz",
                         "../figuras/datos/resultados_validacion.npz"])
ap.add_argument("--nb-temp", default="Entrenamiento_Temp_Ext_Clip_U-Net_FACL.ipynb")
ap.add_argument("--nb-comb", default="Entrenamiento_Ext_Clip_U-Net_Comb_V2.1.ipynb")
ap.add_argument("--nb-ext", default="Entrenamiento_Ext_Clip_U-Net_FACL.ipynb")
args = ap.parse_args()
if args.trial is not None and len(args.exp) != 1:
    ap.error("--trial va con un solo --exp")
if args.sin_animaciones and "animaciones" in args.pasos:
    args.pasos.remove("animaciones")

if not (os.path.isdir("../modelos") and os.path.isdir("../estudios")):
    sys.exit("Corrélo desde Trabajo_Final/notebooks (no encuentro ../modelos y ../estudios).")
os.makedirs(SALIDA, exist_ok=True)


def titulo(txt):
    print("\n" + "=" * 100 + f"\n{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {txt}\n" + "=" * 100, flush=True)


# =====================================================================================================================
# 1) Funciones de las notebooks
# =====================================================================================================================
def celda(ruta, marca):
    """Código de la primera celda de la notebook que contiene `marca` (sin líneas mágicas de IPython)."""
    nb = json.load(open(ruta, encoding="utf-8"))
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and marca in src:
            return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
    sys.exit(f"No encontré en {ruta} la celda con {marca!r}")


G = {"__name__": "notebooks"}           # espacio de nombres compartido, como el de una notebook


def ejecutar(ruta, marca):
    exec(compile(celda(ruta, marca), f"{os.path.basename(ruta)} [{marca}]", "exec"), G)


def mostrar(obj):
    """Reemplazo de IPython.display.display para la terminal."""
    datos = getattr(obj, "data", obj)                 # un Styler muestra su DataFrame
    print(datos.to_string() if hasattr(datos, "to_string") else datos, flush=True)


FUNC_TEMP = celda(args.nb_temp, "def resumen_entrenamiento")
FUNC_COMB = celda(args.nb_comb, "def resumen_entrenamiento")
ejecutar(args.nb_temp, "from modulos.tormentaDataset import TormentaDataset")      # importaciones, device, LATS...
G["display"] = mostrar
CELDA_SEMILLA = celda(args.nb_temp, "SEED = 42")
exec(CELDA_SEMILLA, G)
ejecutar(args.nb_temp, "class UNet_WRF")
ejecutar(args.nb_temp, "def crear_cmap_lightdens")
ejecutar(args.nb_comb, "class CombV21")
ejecutar(args.nb_ext, "def graficar_importancia")
exec(FUNC_TEMP, G)

import matplotlib.pyplot as plt                     # noqa: E402  (el mismo módulo que usan las funciones)
import pandas as pd                                 # noqa: E402
import torch                                        # noqa: E402
import torch.nn as nn                               # noqa: E402
import torch.nn.functional as F                     # noqa: E402
from torch.utils.data import DataLoader             # noqa: E402

plt.show = lambda *a, **k: plt.close("all")         # en la notebook muestra; acá libera la figura ya guardada
device = G["device"]
TormentaDataset, UNet_WRF, CombV21 = G["TormentaDataset"], G["UNet_WRF"], G["CombV21"]


# --- animaciones: misma función de la notebook, pero el fondo del mapa se dibuja una sola vez ---
# En la original, cada cuadro hace ax.cla() y redibuja extensión, fronteras, costas, provincias y grilla, que son
# iguales en todos los cuadros (~1 s por cuadro). Acá solo se cambian los datos del pcolormesh y el título; el resto
# del código (caché, rango, ticks, barras de color, fps y nombre del GIF) es el de la notebook, sin tocar.
UPDATE_RAPIDO = """        mallas = [axes[0].pcolormesh(LONS, LATS, reales_cache[0], transform=crs.PlateCarree(),
                                     cmap=CMAP_LIGHTDENS, vmin=0, vmax=vmax, shading='nearest'),
                  axes[1].pcolormesh(LONS, LATS, predicciones_cache[0], transform=crs.PlateCarree(),
                                     cmap=CMAP_LIGHTDENS, vmin=0, vmax=vmax, shading='nearest')]
        axes[1].set_title(f'Prediction: {nombre_modelo}')

        def update(frame_idx):
            mallas[0].set_array(np.ma.masked_invalid(reales_cache[frame_idx]))
            mallas[1].set_array(np.ma.masked_invalid(predicciones_cache[frame_idx]))
            axes[0].set_title(f'Ground Truth: LIGHTDENS — Frame {frame_idx}')
            pbar.update(1)
            return tuple(mallas)

"""


def animacion_rapida(func_celda):
    """Código de animar_reconstruccion_por_tormenta con el update reemplazado, o None si la celda no tiene la forma
    esperada (en ese caso se usa la original, más lenta)."""
    import re
    m = re.search(r"^def animar_reconstruccion_por_tormenta\(.*?(?=^def |\Z)", func_celda, re.S | re.M)
    if not m:
        return None
    src = m.group(0)
    a = src.find("        def update(frame_idx):")
    b = src.find("        cf_inicial_real, cf_inicial_pred = update(0)")
    if a < 0 or b < 0 or "ax.cla()" not in src[a:b]:
        return None
    return src[:a] + UPDATE_RAPIDO + src[b:]


ANIM_TEMP, ANIM_COMB = animacion_rapida(FUNC_TEMP), animacion_rapida(FUNC_COMB)


class TormentaDatasetN(TormentaDataset):
    """Los primeros n canales, normalizados con sus propios extremos de train (como celda_t16_serafin.py)."""

    def __init__(self, split_dir, stats_path, n):
        super().__init__(split_dir=split_dir, stats_path=stats_path)
        self.n = n
        self.min_X, self.max_X = self.min_X[:n], self.max_X[:n]

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        X = torch.tensor(data["X"][:self.n], dtype=torch.float32)
        y = torch.tensor(data["y"], dtype=torch.float32).unsqueeze(0)
        X = (X - self.min_X) / (self.max_X - self.min_X + 1e-8)
        y = (torch.log(y + 0.1) - self.min_y) / (self.max_y - self.min_y + 1e-8)
        return X, y


class MAEVal:
    """val_loss de la Etapa B oficial: MAE (F.l1_loss) sobre los valores normalizados, promediado por lote."""

    def val_reset(self):
        self.suma, self.n = 0.0, 0

    def val_acumular(self, pred, y):
        self.suma += float(F.l1_loss(pred, y))
        self.n += 1

    def val_resultado(self):
        return self.suma / self.n


# =====================================================================================================================
# 2) Carga de un modelo (lo mismo que celda_t16_serafin.py, más el recálculo de la validación)
# =====================================================================================================================
def preparar(exp, chequear=True):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    perdida, modo = exp.split("_")
    nombre = NOMBRES[exp]
    info = json.load(open(f"../estudios/arq_t16_{exp}.json"))
    arq, k = info["arq"], info["k"]
    n_can = 9 if modo == "t7t8" else 3 * (1 + k)
    est = optuna.load_study(study_name="etapa_B_" + ESTUDIOS[exp],
                            storage=JournalStorage(JournalFileBackend(f"../estudios/optuna_etapa_B_t16_{exp}.log")))
    completos = [x for x in est.trials if x.state.name == "COMPLETE"]
    t = min(completos, key=lambda x: x.value) if args.trial is None else \
        next(x for x in completos if x.number == args.trial)
    dir_trial = f"../modelos/etapa_B_t16_{exp}/trial_{t.number:04d}"

    dir_ds = "../dataset_temporal_t7t8" if modo == "t7t8" else "../dataset_temporal_k8"
    ruta_stats = f"{dir_ds}/stats.npz"
    train_ds = TormentaDatasetN(f"{dir_ds}/train", ruta_stats, n_can)
    val_ds = TormentaDatasetN(f"{dir_ds}/val", ruta_stats, n_can)
    st = np.load(ruta_stats)
    nombres_can = [str(c) for c in st["canales"]][:n_can] if "canales" in st.files else [f"canal_{i}" for i in
                                                                                        range(n_can)]
    if not PRUEBA:
        assert (len(train_ds), len(val_ds)) == (8999, N_VAL), (len(train_ds), len(val_ds))

    pesos = torch.load(f"{dir_trial}/{args.ckpt}", map_location=device, weights_only=False)  # checkpoint propio
    curva = pd.read_csv(f"{dir_trial}/curva.csv")
    fila = curva[curva["epoca"] == int(pesos["epoca"])].iloc[0]
    assert abs(pesos["val"] - fila["val_loss"]) < 1e-6, (pesos["val"], fila["val_loss"])
    if args.ckpt == "best.pt":
        assert abs(float(pesos["val"]) - t.value) < 1e-6, (pesos["val"], t.value)

    checkpoint = dict(
        model_state_dict=pesos["modelo"], arquitectura=arq, in_channels=n_can, nombres_canales=nombres_can, k=k,
        batch_size=t.params["batch_size"], lr=t.params["lr"], epochs_entrenadas=len(curva),
        historial_train_loss=curva["train_loss"].tolist(), historial_val_loss=curva["val_loss"].tolist(),
        historial_tiempo_epoch=curva["seg_epoca"].tolist(), mejor_val_loss=float(curva["val_loss"].min()),
        mejor_epoca=int(pesos["epoca"]), patience=15 if perdida == "comb" else "sin early stopping",
    )
    modelo = UNet_WRF(in_channels=n_can, **arq).to(device)
    modelo.load_state_dict(pesos["modelo"])
    modelo.eval()
    n_par = sum(p.numel() for p in modelo.parameters())
    assert n_par == t.user_attrs["n_parametros"], (n_par, t.user_attrs["n_parametros"])

    ctx = dict(exp=exp, perdida=perdida, modo=modo, nombre=nombre, slug=nombre.replace(" ", "_").lower(), trial=t,
               k=k, n_can=n_can, nombres_can=nombres_can, train_ds=train_ds, val_ds=val_ds, modelo=modelo,
               checkpoint=checkpoint, val_pt=float(pesos["val"]), n_par=n_par, dir_exp=f"{SALIDA}/{exp}",
               train_loader=DataLoader(train_ds, batch_size=t.params["batch_size"], shuffle=True),
               val_loader=DataLoader(val_ds, batch_size=BATCH_VAL_B, shuffle=False))
    os.makedirs(ctx["dir_exp"], exist_ok=True)

    if not chequear:
        return ctx
    # Recalcula la pérdida de validación con la que se eligió el ensayo: confirma pesos, canales y normalización
    crit = criterio(ctx)
    crit.val_reset()
    with torch.no_grad():
        for X, y in ctx["val_loader"]:
            crit.val_acumular(modelo(X.to(device)), y.to(device))
    val = crit.val_resultado()
    tol = abs(val - ctx["val_pt"]) < 1e-5 if perdida == "ofi" else abs(val - ctx["val_pt"]) / ctx["val_pt"] < 1e-3
    print(f"{nombre} | ensayo {t.number} ({args.ckpt}) | k={k} -> {n_can} canales {nombres_can} | {n_par:,} parámetros"
          f" | época {checkpoint['mejor_epoca']} de {len(curva)} | val recalculada {val:.6g} (Clementina "
          f"{ctx['val_pt']:.6g}) | {t.params}", flush=True)
    if not tol:
        raise RuntimeError(f"La validación recalculada ({val}) no coincide con la de Clementina ({ctx['val_pt']}): "
                           "revisar dataset, pesos o pérdida.")
    json.dump(dict(experimento=exp, nombre=nombre, trial=t.number, ckpt=args.ckpt, epoca=checkpoint["mejor_epoca"],
                   epocas=len(curva), val=ctx["val_pt"], val_recalculada=val, k=k, n_canales=n_can,
                   canales=nombres_can, n_parametros=n_par, arq=arq, params=t.params),
              open(f"{ctx['dir_exp']}/modelo.json", "w"), indent=1, ensure_ascii=False)
    return ctx


def criterio(ctx):
    if ctx["perdida"] == "ofi":
        return MAEVal()
    # solo se usa la validación: max_prob y la rampa no intervienen
    return CombV21(ctx["val_ds"].desnormalizar_y, peso_positivo=W_POS_COMB,
                   max_prob=ctx["trial"].params["max_prob"], epocas_para_max_prob=60, pasos_por_epoca=1)


def activar(ctx):
    """Deja el espacio de nombres como lo dejaría la celda de carga de la notebook de ese modelo."""
    exec(FUNC_COMB if ctx["perdida"] == "comb" else FUNC_TEMP, G)
    rapida = ANIM_COMB if ctx["perdida"] == "comb" else ANIM_TEMP
    if rapida and not args.animacion_original:
        exec(rapida, G)
    elif not args.animacion_original:
        print("AVISO: no pude acelerar las animaciones (la celda cambió); uso la función original")
    G["display"] = mostrar
    exec(CELDA_SEMILLA, G)
    G.update(NOMBRE_MODELO=ctx["nombre"], NOMBRES_CANALES=ctx["nombres_can"], N_CANALES=ctx["n_can"],
             modelo=ctx["modelo"], checkpoint=ctx["checkpoint"], train_dataset=ctx["train_ds"],
             val_dataset=ctx["val_ds"], train_loader=ctx["train_loader"], val_loader=ctx["val_loader"],
             TRIAL=ctx["trial"].number)


# =====================================================================================================================
# 3) Pasos por modelo
# =====================================================================================================================
def paso_entrenamiento(ctx):
    ck, nombre = ctx["checkpoint"], ctx["nombre"]
    G["resumen_entrenamiento"](ck, nombre, ctx["train_loader"], ctx["val_loader"], ck["batch_size"])
    df_historial = G["mostrar_historial_tabular"](ck)
    with open(f"../modelos/historial_{nombre}.txt", "w", encoding="utf-8") as f:
        f.write("=== HISTORIAL DE ENTRENAMIENTO ===\n")
        f.write(df_historial.to_string(index=False))
    G["graficar_curva_error"](ck, nombre_modelo=nombre)


VENTANAS_SSIM = [3, 5, 7, 11, 15]


def paso_metricas(ctx):
    m, ds, nombre, slug = ctx["modelo"], ctx["val_ds"], ctx["nombre"], ctx["slug"]
    data_range_val = G["calcular_data_range_global"](ds)
    df_metricas = G["evaluar_dataset"](m, ds, data_range=data_range_val)
    for g in ("mse", "rmse", "mae", "pod", "far", "csi", "ssim"):
        G[f"graficar_{g}"](df_metricas, nombre_modelo=nombre)
    df_ssim = G["evaluar_ssim_ventanas"](modelo=m, dataset=ds, win_sizes=VENTANAS_SSIM)
    G["graficar_sensibilidad_ssim_ventanas"](df_ssim, VENTANAS_SSIM, nombre)
    r2_completo = G["calcular_r2_global"](m, ds, nombre_modelo=nombre, ignorar_borde=0)
    r2_sin_bordes = G["calcular_r2_global"](m, ds, nombre_modelo=nombre, ignorar_borde=10)
    matriz_fss = G["calcular_matriz_fss_dataset"](m, ctx["val_loader"], ds)
    G["graficar_heatmap_fss"](matriz_fss, nombre_modelo=nombre)
    res = f"../results/{slug}"
    os.makedirs(res, exist_ok=True)
    df_metricas.to_csv(f"{res}/metricas_por_muestra.csv", index=False)
    df_ssim.to_csv(f"{res}/ssim_ventanas.csv", index=False)
    pd.DataFrame(matriz_fss).to_csv(f"{res}/matriz_fss.csv")
    print(df_metricas.describe().T)
    print(f"R2 completo {r2_completo:.4f} | sin bordes {r2_sin_bordes:.4f}")


def paso_figuras(ctx):
    m, ds, nombre = ctx["modelo"], ctx["val_ds"], ctx["nombre"]
    G["graficar_distribucion_curvas"](m, ds, nombre)
    G["graficar_distribucion_curvas_por_tormenta"](m, ds, nombre)
    df_metricas = pd.read_csv(f"../results/{ctx['slug']}/metricas_por_muestra.csv")
    G["graficar_picos_de_error"](df_metricas, m, ds, nombre_modelo=nombre)
    G["graficar_reconstruccion"](m, ds, nombre_modelo=nombre, idx=None)      # al azar, con la semilla 42


def cpus_disponibles():
    """Núcleos que el contenedor deja usar (límite del cgroup; os.cpu_count() muestra los de todo el nodo)."""
    for cuota, periodo in (("/sys/fs/cgroup/cpu.max", None),
                           ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if periodo is None:
                q, per = open(cuota).read().split()
            else:
                q, per = open(cuota).read().strip(), open(periodo).read().strip()
            if q not in ("max", "-1"):
                return max(1, int(int(q) / int(per)))
        except Exception:
            pass
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def solo_tormenta(tormenta):
    """Hace que la función de la notebook anime una sola tormenta (la usa cada proceso hijo)."""
    original = G["agrupar_indices_por_tormenta"]
    G["agrupar_indices_por_tormenta"] = lambda ds: {k: v for k, v in original(ds).items() if k == tormenta}


def paso_animaciones(ctx):
    import subprocess
    n = args.procesos_animacion or min(4, cpus_disponibles())
    grupos = G["agrupar_indices_por_tormenta"](ctx["val_ds"])
    if n <= 1 or len(grupos) <= 1:
        G["animar_reconstruccion_por_tormenta"](ctx["modelo"], ctx["val_ds"], nombre_modelo=ctx["nombre"])
        return
    # Cada tormenta en un proceso aparte (python nuevo, con su propio contexto de CUDA): misma función, mismo GIF
    base = [sys.executable, os.path.abspath(__file__), "--exp", ctx["exp"], "--ckpt", args.ckpt,
            "--nb-temp", args.nb_temp, "--nb-comb", args.nb_comb, "--nb-ext", args.nb_ext]
    if args.trial is not None:
        base += ["--trial", str(args.trial)]
    if args.animacion_original:
        base += ["--animacion-original"]
    pendientes = sorted(grupos, key=lambda t: -len(grupos[t]))        # las más largas primero
    print(f"Animo {len(pendientes)} tormentas con {n} procesos en paralelo ({cpus_disponibles()} núcleos "
          f"disponibles); el detalle de cada una queda en {ctx['dir_exp']}/animacion_<tormenta>.log", flush=True)
    corriendo, fallidas = {}, []
    while pendientes or corriendo:
        while pendientes and len(corriendo) < n:
            t = pendientes.pop(0)
            log = open(f"{ctx['dir_exp']}/animacion_{t}.log", "w")
            corriendo[t] = (subprocess.Popen(base + ["--_tormenta", t], stdout=log, stderr=subprocess.STDOUT),
                            log, time.time())
        time.sleep(20)
        for t, (proc, log, t0) in list(corriendo.items()):
            if proc.poll() is not None:
                log.close()
                del corriendo[t]
                print(f"  tormenta {t} ({len(grupos[t])} pasos): "
                      f"{'lista' if proc.returncode == 0 else 'FALLÓ'} en {(time.time() - t0) / 60:.1f} min", flush=True)
                if proc.returncode != 0:
                    fallidas.append(t)
    if fallidas:
        raise RuntimeError(f"fallaron las animaciones de {fallidas}: ver {ctx['dir_exp']}/animacion_<tormenta>.log")


def a_entero(ds, t):
    """Desnormaliza un mapa y lo redondea, como en las métricas (celda_resultados_validacion.py)."""
    v = np.round(ds.desnormalizar_y(t).numpy())
    assert v.min() >= 0 and v.max() <= 255, (v.min(), v.max())
    return v.astype(np.uint8)


def paso_predicciones(ctx):
    m, ds = ctx["modelo"], ctx["val_ds"]
    n, tam = len(ds), 297
    pred = np.zeros((n, tam, tam), dtype=np.uint8)
    real = np.zeros((n, tam, tam), dtype=np.uint8)
    with torch.no_grad():
        for a in range(0, n, BATCH_VAL_B):
            lote = [ds[i] for i in range(a, min(a + BATCH_VAL_B, n))]
            X = torch.stack([x for x, _ in lote]).to(device)
            p = m(X).cpu().squeeze(1).clamp(0, 1)
            for j, (_, y) in enumerate(lote):
                pred[a + j] = a_entero(ds, p[j])
                real[a + j] = a_entero(ds, y.squeeze())
    archivos = np.array([f.name for f in ds.files])
    os.makedirs(f"{SALIDA}/predicciones", exist_ok=True)
    ruta = f"{SALIDA}/predicciones/pred_{ctx['exp']}.npz"
    np.savez_compressed(ruta, archivos=archivos, y_real=real, pred=pred)
    act = (real > 0) | (pred > 0)
    csi = [((r > 0) & (q > 0)).sum() / a_.sum() for r, q, a_ in zip(real, pred, act) if a_.any()]
    print(f"Guardado {ruta} ({os.path.getsize(ruta) / 1e6:.1f} MB) | control: CSI medio {np.mean(csi):.4f}")


# --- campo receptivo efectivo: celda_campo_receptivo_efectivo.py hecha función (mismo algoritmo y parámetros) ---
def _campo_teorico(kernels, tam=297, margen=100):
    from fractions import Fraction

    def _conv(S, k, n):
        r = k // 2
        return {j for i in S for j in range(i - r, i + r + 1) if 0 <= j < n}

    def _pool(S):
        return {2 * i + d for i in S for d in (0, 1)}

    def _up(S, nlow):
        out = set()
        for i in S:
            s = Fraction(i * (nlow - 1), 2 * nlow - 1)
            f = s.numerator // s.denominator
            out.add(f)
            if s.denominator != 1 and f + 1 < nlow:
                out.add(f + 1)
        return out

    L = len(kernels)
    div = 2 ** L
    n1 = ((tam // div) + 1) * div
    pad_izq = (n1 - tam) // 2
    ns = [n1 // 2 ** i for i in range(L + 1)]
    ks = list(kernels) + [kernels[-1]]
    mejor = 0
    for p in range(margen, tam - margen):
        S = {p + pad_izq}
        skips = []
        for lev in range(L):
            S = _conv(_conv(S, ks[lev], ns[lev]), ks[lev], ns[lev])
            skips.append(S)
            S = _up(S, ns[lev + 1])
        S = _conv(_conv(S, ks[L], ns[L]), ks[L], ns[L])
        for lev in range(L - 1, -1, -1):
            S = _pool(S) | skips[lev]
            S = _conv(_conv(S, ks[lev], ns[lev]), ks[lev], ns[lev])
        mejor = max(mejor, max(S) - min(S) + 1)
    return mejor


def paso_campo(ctx, n_muestras=100, n_pixeles=20, margen=100, semilla=0, km_por_pixel=2.0, tam=297):
    m, ds, nombre = ctx["modelo"], ctx["val_ds"], ctx["nombre"]
    m.eval()
    banderas = [p.requires_grad for p in m.parameters()]
    for p_ in m.parameters():
        p_.requires_grad_(False)
    sigmoide_original = m.sigmoid
    m.sigmoid = nn.Identity()                       # se mide antes de la sigmoide
    try:
        kernels = [b[0].kernel_size[0] for b in m.enc_blocks]
        L_teo = _campo_teorico(kernels, tam, margen)
        print(f"{nombre}: kernels {kernels}, campo teórico {L_teo}x{L_teo}")
        rng = np.random.default_rng(semilla)
        elegidas = []
        for k in rng.permutation(len(ds)):
            _, y = ds[int(k)]
            if float(y.max()) > 0:
                elegidas.append(int(k))
            if len(elegidas) == n_muestras:
                break
        lado = tam - 2 * margen
        pixeles = {k: [(margen + int(i), margen + int(j)) for i, j in rng.integers(0, lado, size=(n_pixeles, 2))]
                   for k in elegidas}
        H = margen
        yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
        bins = np.floor(np.hypot(yy, xx)).astype(int)
        R_MAX = int(bins.max())

        def acumulada(mapa):
            h = np.bincount(bins.ravel(), weights=mapa.ravel(), minlength=R_MAX + 1)
            return np.cumsum(h) / h.sum()

        def primer_radio(acum, frac):
            return int(np.argmax(acum >= frac))

        suma = np.zeros((2 * H + 1, 2 * H + 1))
        r50s, r90s, fuera = [], [], []
        for k in elegidas:
            X, _ = ds[k]
            x = X.unsqueeze(0).to(device).requires_grad_(True)
            salida = m(x)
            for (i, j) in pixeles[k]:
                g, = torch.autograd.grad(salida[0, 0, i, j], x, retain_graph=True)
                mapa = g.abs().sum(dim=1)[0].cpu().numpy().astype("float64")
                total = mapa.sum()
                if total <= 0:
                    continue
                mapa /= total
                vent = mapa[i - H:i + H + 1, j - H:j + H + 1]
                fuera.append(1.0 - vent.sum())
                suma += vent
                ac = acumulada(vent)
                r50s.append(primer_radio(ac, 0.5))
                r90s.append(primer_radio(ac, 0.9))
    finally:
        m.sigmoid = sigmoide_original
        for p_, b in zip(m.parameters(), banderas):
            p_.requires_grad_(b)
    n = len(r90s)
    medio = suma / n
    ac = acumulada(medio)
    r50, r90 = primer_radio(ac, 0.5), primer_radio(ac, 0.9)
    r50s, r90s = np.array(r50s), np.array(r90s)
    res = dict(modelo=nombre, n_muestras=len(elegidas), n_mapas=n, kernels=kernels, campo_teorico=L_teo, r50=r50,
               r90=r90, r50_km=r50 * km_por_pixel, r90_km=r90 * km_por_pixel, r90_media_individual=float(r90s.mean()),
               r90_desvio_individual=float(r90s.std()), r50_media_individual=float(r50s.mean()),
               influencia_fuera_ventana=float(np.mean(fuera)))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump(res, open(f"{ctx['dir_exp']}/campo_efectivo.json", "w"), indent=1, ensure_ascii=False)
    np.savez(f"{ctx['dir_exp']}/campo_efectivo.npz", nombres=np.array([nombre]), medio=medio[None], acum=ac[None],
             r50=np.array([r50]), r90=np.array([r90]), L_teo=np.array([L_teo]), r90_ind=np.array([r90s.mean()]),
             km_por_pixel=km_por_pixel)


# --- costo: medir() de celda_tiempo_inferencia.py, que además devuelve los números ---
def paso_costo(ctx, n_calent=20, n_med=200, n_cpu=20, lote_grande=16, lote_entr=8, n_muestras=32):
    import copy
    m, ds, nombre = ctx["modelo"], ctx["val_ds"], ctx["nombre"]
    es_cuda = device.type == "cuda"

    def _sync():
        if es_cuda:
            torch.cuda.synchronize()

    def _ms(ts):
        ts = np.array(ts) * 1e3
        return dict(media=float(ts.mean()), desvio=float(ts.std()), mediana=float(np.median(ts)),
                    minimo=float(ts.min()))

    res = dict(modelo=nombre, n_parametros=ctx["n_par"], mb_parametros=ctx["n_par"] * 4 / 1e6,
               dispositivo=device.type, gpu=torch.cuda.get_device_name(0) if es_cuda else None,
               hilos_cpu=torch.get_num_threads(), pytorch=torch.__version__)
    m.eval()
    rng = np.random.default_rng(0)
    ids = rng.permutation(len(ds))[:n_muestras]
    xs = [ds[int(i)][0].unsqueeze(0).to(device) for i in ids]
    with torch.no_grad():
        for k in range(n_calent):
            m(xs[k % len(xs)])
        _sync()
        ts = []
        for k in range(n_med):
            x = xs[k % len(xs)]
            _sync()
            t0 = time.perf_counter()
            m(x)
            _sync()
            ts.append(time.perf_counter() - t0)
    res["ms_lote_1"] = _ms(ts)
    xb = torch.cat([xs[k % len(xs)] for k in range(lote_grande)])
    with torch.no_grad():
        for _ in range(5):
            m(xb)
        _sync()
        ts = []
        for _ in range(30):
            _sync()
            t0 = time.perf_counter()
            m(xb)
            _sync()
            ts.append((time.perf_counter() - t0) / lote_grande)
    res[f"ms_por_muestra_lote_{lote_grande}"] = _ms(ts)
    del xb
    mc = copy.deepcopy(m).to("cpu").eval()
    xc = [x.cpu() for x in xs[:4]]
    with torch.no_grad():
        mc(xc[0])
        ts = []
        for k in range(n_cpu):
            t0 = time.perf_counter()
            mc(xc[k % len(xc)])
            ts.append(time.perf_counter() - t0)
    res["ms_cpu_lote_1"] = _ms(ts)
    del mc, xc
    if es_cuda:
        torch.cuda.empty_cache()
        _sync()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            m(xs[0])
        _sync()
        res["mb_extra_inferencia_lote_1"] = (torch.cuda.max_memory_allocated() - base) / 1e6
        banderas = [p.requires_grad for p in m.parameters()]
        for p in m.parameters():
            p.requires_grad_(True)
        m.train()
        xb = torch.cat([xs[k % len(xs)] for k in range(lote_entr)])
        torch.cuda.empty_cache()
        _sync()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = m(xb)
        out.mean().backward()
        _sync()
        res[f"mb_extra_entrenamiento_lote_{lote_entr}"] = (torch.cuda.max_memory_allocated() - base) / 1e6
        m.zero_grad(set_to_none=True)
        m.eval()
        for p, b in zip(m.parameters(), banderas):
            p.requires_grad_(b)
        del out, xb
        torch.cuda.empty_cache()
    res["horas_entrenamiento_clementina"] = sum(ctx["checkpoint"]["historial_tiempo_epoch"]) / 3600
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump(res, open(f"{ctx['dir_exp']}/costo.json", "w"), indent=1, ensure_ascii=False)


# --- importancia por permutación: pfi_incremental de la notebook Temp, con la pérdida de validación de cada modelo ---
def paso_pfi(ctx, n_repeats, seed=0):
    m, nombres = ctx["modelo"], ctx["nombres_can"]
    # mismos lotes y en el mismo orden que val_loader (shuffle=False); solo se lee del disco en paralelo
    val_loader = DataLoader(ctx["val_ds"], batch_size=BATCH_VAL_B, shuffle=False, num_workers=args.pfi_lectores,
                            persistent_workers=args.pfi_lectores > 0, pin_memory=device.type == "cuda")
    glob_ = args.pfi_global
    suf = "_global" if glob_ else ""
    ruta = f"{ctx['dir_exp']}/pfi{suf}.npz"
    crit = criterio(ctx)
    m.eval()
    crit.val_reset()
    with torch.no_grad():
        for x, y in val_loader:
            crit.val_acumular(m(x.to(device)), y.to(device))
    base = crit.val_resultado()
    if glob_:
        X_all = torch.cat([x for x, _ in val_loader])       # todo el conjunto de validación, en el mismo orden
        Y_all = torch.cat([y for _, y in val_loader])
        N = X_all.size(0)
        print(f"PFI global: {N} muestras en memoria ({X_all.numel() * X_all.element_size() / 2**30:.1f} GB)")
    print(f"Pérdida de referencia: {base:.6g} (en el entrenamiento, época {ctx['checkpoint']['mejor_epoca']}: "
          f"{ctx['val_pt']:.6g})")
    deltas = []
    if os.path.exists(ruta):
        z = np.load(ruta, allow_pickle=True)
        assert list(z["nombres"]) == list(nombres), "el .npz es de otras variables"
        deltas = [list(r) for r in z["deltas"]]
        print(f"Retomo desde la repetición {len(deltas) + 1} ({ruta})")
    for rep in range(len(deltas), n_repeats):
        t0 = time.time()
        g = torch.Generator().manual_seed(seed + rep)
        fila = []
        for c in range(len(nombres)):
            crit.val_reset()
            if glob_:
                perm = torch.randperm(N, generator=g)
                with torch.no_grad():
                    for i in range(0, N, BATCH_VAL_B):
                        x = X_all[i:i + BATCH_VAL_B].clone()
                        x[:, c] = X_all[perm[i:i + BATCH_VAL_B], c]   # canal c de otras muestras del conjunto
                        crit.val_acumular(m(x.to(device)), Y_all[i:i + BATCH_VAL_B].to(device))
            else:
              with torch.no_grad():
                for x, y in val_loader:
                    x = x.clone().to(device)
                    y = y.to(device)
                    idx = torch.randperm(x.size(0), generator=g).to(device)
                    x[:, c] = x[idx, c]                 # permuta el canal c entre las muestras del lote
                    crit.val_acumular(m(x), y)
            fila.append(crit.val_resultado() - base)
        deltas.append(fila)
        np.savez(ruta, nombres=np.array(nombres), deltas=np.array(deltas), base=base)
        dur = time.time() - t0
        print(f"Repetición {rep + 1}/{n_repeats} guardada ({dur / 60:.1f} min; faltan ~"
              f"{dur * (n_repeats - rep - 1) / 3600:.1f} h)", flush=True)
    D = np.array(deltas)
    df = pd.DataFrame({"feature": list(nombres), "importance_mean": D.mean(axis=0),
                       "importance_std": D.std(axis=0), "n_repeats": D.shape[0]}
                      ).sort_values("importance_mean", ascending=False)
    df.to_csv(f"{ctx['dir_exp']}/pfi{suf}.csv", index=False)
    print(df.to_string(index=False))
    G["graficar_importancia"](df, nombre=ctx["nombre"] + (" global" if glob_ else ""))


# --- reunir: la celda de la Comb V2.1 que arma ../resultados_<modelo>/ y su .zip, para cualquier modelo ---
def paso_reunir(ctx):
    import glob
    import re
    import shutil
    import subprocess
    import zipfile
    NOMBRE, NOMBRE_MODELO = ctx["slug"], ctx["nombre"]
    SAL = f"../resultados_{NOMBRE}"
    IMG, MOD, VID, RES = "../images", "../modelos", "../videos&gifs", f"../results/{NOMBRE}"
    faltan = []

    def ultima(carpeta, base, ext):
        cands = []
        for ruta in glob.glob(os.path.join(carpeta, f"{glob.escape(base)}*{ext}")):
            mm = re.fullmatch(re.escape(base) + r"(?:_(\d+))?" + re.escape(ext), os.path.basename(ruta))
            if mm:
                cands.append((int(mm.group(1) or 0), ruta))
        return max(cands)[1] if cands else None

    def copiar(origen, destino, requerido=True):
        if origen is None or not os.path.exists(origen):
            if requerido:
                faltan.append(destino)
            return False
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        shutil.copy2(origen, destino)
        return True

    if os.path.exists(SAL):
        shutil.rmtree(SAL)
    os.makedirs(SAL)
    copiar(os.path.join(MOD, f"historial_{NOMBRE_MODELO}.txt"), f"{SAL}/historial_entrenamiento.txt")
    copiar(ultima(IMG, f"curva_error_{NOMBRE}", ".png"), f"{SAL}/curva_error.png")
    for mt in ("mse", "rmse", "mae", "ssim", "pod", "far", "csi"):
        copiar(ultima(IMG, f"{mt}_{NOMBRE}", ".png"), f"{SAL}/metricas/{mt}.png")
    copiar(ultima(IMG, f"fss_heatmap_{NOMBRE}", ".png"), f"{SAL}/metricas/fss_heatmap.png")
    copiar(ultima(IMG, f"sensibilidad_ssim_ventanas_{NOMBRE}", ".png"), f"{SAL}/metricas/sensibilidad_ssim_ventanas.png")
    for suf in ("full", "noedge10"):
        copiar(ultima(IMG, f"residuals_{NOMBRE}_{suf}", ".png"), f"{SAL}/metricas/residuals_{suf}.png")
        copiar(os.path.join(MOD, f"r2_{NOMBRE}_{suf}.txt"), f"{SAL}/metricas/r2_{suf}.txt")
    for csv in ("metricas_por_muestra.csv", "ssim_ventanas.csv", "matriz_fss.csv"):
        copiar(os.path.join(RES, csv), f"{SAL}/metricas/{csv}")
    copiar(ultima(IMG, f"dist_curvas_{NOMBRE}", ".png"), f"{SAL}/distribucion_curvas/dist_curvas.png")
    patron = rf"dist_curvas_{re.escape(NOMBRE)}_(\d{{4}}-\d{{2}}-\d{{2}}_\d{{4}})(?:_\d+)?\.png"
    tormentas = sorted({re.fullmatch(patron, os.path.basename(r)).group(1)
                        for r in glob.glob(os.path.join(IMG, f"dist_curvas_{NOMBRE}_*.png"))
                        if re.fullmatch(patron, os.path.basename(r))})
    if not tormentas:
        faltan.append("distribucion_curvas/dist_curvas_<tormenta>.png")
    for t in tormentas:
        copiar(ultima(IMG, f"dist_curvas_{NOMBRE}_{t}", ".png"), f"{SAL}/distribucion_curvas/dist_curvas_{t}.png")
    for ruta in sorted(glob.glob(os.path.join(IMG, f"reconstruccion_{NOMBRE}_idx_*.png"))):
        copiar(ruta, f"{SAL}/reconstrucciones/" + os.path.basename(ruta).replace(f"reconstruccion_{NOMBRE}_",
                                                                                 "reconstruccion_"), requerido=False)
    gifs = sorted(glob.glob(os.path.join(VID, f"reconstruction_{NOMBRE}_*.gif")))
    if not gifs and "animaciones" in args.pasos:
        faltan.append("animaciones/reconstruction_<tormenta>.mp4")
    hay_ffmpeg = shutil.which("ffmpeg") is not None
    for g in gifs:
        t = os.path.basename(g)[len(f"reconstruction_{NOMBRE}_"):-len(".gif")]
        os.makedirs(f"{SAL}/animaciones", exist_ok=True)
        mp4 = f"{SAL}/animaciones/reconstruction_{t}.mp4"
        if hay_ffmpeg:
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", g, "-movflags", "faststart",
                                "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                                "-c:v", "libx264", "-crf", "23", mp4])
            if r.returncode == 0:
                continue
            print(f"AVISO: ffmpeg falló con {g}; se deja el GIF")
        copiar(g, f"{SAL}/animaciones/reconstruction_{t}.gif")
    if gifs and not hay_ffmpeg:
        print("AVISO: no hay ffmpeg; las animaciones quedaron en GIF")
    # lo que agrega la evaluación de 16 minutos
    copiar(f"{ctx['dir_exp']}/modelo.json", f"{SAL}/modelo.json")
    copiar(f"{ctx['dir_exp']}/campo_efectivo.json", f"{SAL}/campo_efectivo.json", requerido="campo" in args.pasos)
    copiar(f"{ctx['dir_exp']}/costo.json", f"{SAL}/costo.json", requerido="costo" in args.pasos)
    pide_pfi = ctx["exp"] in args.pfi
    copiar(f"{ctx['dir_exp']}/pfi.csv", f"{SAL}/metricas/pfi.csv", requerido=pide_pfi)
    copiar(f"{IMG}/pfi_plot_{NOMBRE_MODELO}.png", f"{SAL}/metricas/pfi.png", requerido=pide_pfi)
    ruta_zip = f"{SAL}.zip"
    with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for raiz, _, archivos in os.walk(SAL):
            for a in archivos:
                ruta = os.path.join(raiz, a)
                z.write(ruta, os.path.join(NOMBRE, os.path.relpath(ruta, SAL)))
    print(f"ZIP: {ruta_zip} ({os.path.getsize(ruta_zip) / 1e6:.1f} MB)")
    if faltan:
        raise RuntimeError("faltan: " + ", ".join(faltan))


FUNCIONES = dict(entrenamiento=paso_entrenamiento, metricas=paso_metricas, figuras=paso_figuras,
                 animaciones=paso_animaciones, predicciones=paso_predicciones, campo=paso_campo, costo=paso_costo,
                 pfi=lambda ctx: paso_pfi(ctx, args.pfi_reps), reunir=paso_reunir)


# =====================================================================================================================
# 4) Comparativo (Capítulo 6), sobre las estimaciones redondeadas
# =====================================================================================================================
def metricas(Y, P, ssim=True, fss_cfg=((15, 3),)):
    """metricas_resultados.metricas (Sección 6.1): MSE, RMSE, MAE, SSIM, POD, FAR y CSI promediados sobre los pasos
    de tiempo con columnas activas; R2, sesgo y FSS globales."""
    from scipy.ndimage import uniform_filter
    from skimage.metrics import structural_similarity
    mse, rmse, mae, ss, pod, far, csi = [], [], [], [], [], [], []
    n = sy = syy = sres = sdif = 0.0
    num = {c: 0.0 for c in fss_cfg}
    den = {c: 0.0 for c in fss_cfg}
    for y, p in zip(Y, P):
        y = y.astype(np.float64)
        p = p.astype(np.float64)
        act = (y > 0) | (p > 0)
        if not act.any():
            continue
        d = (y - p)[act]
        mse.append((d ** 2).mean())
        rmse.append(np.sqrt((d ** 2).mean()))
        mae.append(np.abs(d).mean())
        if ssim:
            _, mapa = structural_similarity(y, p, win_size=7, data_range=150, full=True)
            ss.append(mapa[act].mean())
        H = ((y > 0) & (p > 0)).sum()
        M = ((y > 0) & (p == 0)).sum()
        Fp = ((y == 0) & (p > 0)).sum()
        pod.append(H / (H + M) if H + M else np.nan)
        far.append(Fp / (H + Fp) if H + Fp else np.nan)
        csi.append(H / (H + M + Fp))
        n += act.sum()
        sy += y[act].sum()
        syy += (y[act] ** 2).sum()
        sres += (d ** 2).sum()
        sdif += (-d).sum()
        for (u, v) in fss_cfg:
            O = uniform_filter((y >= u).astype(np.float64), v, mode="constant")
            Pf = uniform_filter((p >= u).astype(np.float64), v, mode="constant")
            num[(u, v)] += ((O - Pf) ** 2)[act].sum()
            den[(u, v)] += (O ** 2 + Pf ** 2)[act].sum()
    ybar = sy / n
    out = dict(MSE=np.mean(mse), RMSE=np.mean(rmse), MAE=np.mean(mae), SSIM=np.mean(ss) if ssim else np.nan,
               R2=1 - sres / (syy - n * ybar ** 2), sesgo=sdif / n, POD=np.nanmean(pod), FAR=np.nanmean(far),
               CSI=np.mean(csi), pasos_activos=len(mse))
    for (u, v) in fss_cfg:
        out[f"FSS_u{u}_v{v}"] = 1 - num[(u, v)] / den[(u, v)]
    return {k: float(x) for k, x in out.items()}


def tormentas(archivos):
    T = [dt.datetime.strptime(a[11:30], "%Y-%m-%d_%H-%M-%S") for a in archivos]
    cortes = [0] + [k for k in range(1, len(T)) if (T[k] - T[k - 1]).total_seconds() > 120] + [len(T)]
    return [(a, b, f"{T[a]:%Y-%m-%d_%H%M}") for a, b in zip(cortes[:-1], cortes[1:])]


def nucleos(REAL, EST, archivos, UNION=3, ENTORNO=8, MIN_COLUMNAS=5):
    """analisis_nucleos.py (Tabla 6.3) con la lista de modelos como parámetro."""
    from scipy import ndimage as ndi
    PASO_MIN, NUEVO_MIN, ANTIGUO_MIN, K = 2, 10, 30, 5
    OCHO = np.ones((3, 3), bool)
    torm = [(a, b) for a, b, _ in tormentas(archivos)]
    claves = list(EST)
    filas = []
    for s, (a, b) in enumerate(torm):
        ant_lab, ant_nac = None, {}
        for t in range(a, b):
            y = REAL[t]
            act = y > 0
            if not act.any():
                ant_lab, ant_nac = None, {}
                continue
            lab, n = ndi.label(ndi.binary_dilation(act, OCHO, iterations=UNION), OCHO)
            ids = np.arange(1, n + 1)
            nac = {}
            for i in ids:
                nac[i] = t
                if ant_lab is not None:
                    for p in np.unique(ant_lab[lab == i]):
                        if p:
                            nac[i] = min(nac[i], ant_nac[p])
            dist, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
            cerca = lab[idx[0], idx[1]]
            cerca[dist > ENTORNO] = 0
            ncol = ndi.sum(act, lab, ids)
            ssim_ = ndi.sum(y.astype(float), lab, ids)
            sest = [ndi.sum(EST[k][t].astype(float), cerca, ids) for k in claves]
            for j, i in enumerate(ids):
                if ncol[j] >= MIN_COLUMNAS:
                    filas.append([s, t - a, t - nac[i], ncol[j], ssim_[j]] + [e[j] for e in sest])
            ant_lab, ant_nac = lab, nac
    R = np.array(filas, float)
    cols = {k: np.zeros(4) for k in claves}
    for a, b in torm:
        act = REAL[a:b] > 0
        for t in range(K, b - a):
            antes = act[t - K:t].any(0)
            apag = antes & ~act[t]
            enc = act[t] & ~antes
            for k in claves:
                p = EST[k][a + t] > 0
                cols[k] += [p[apag].sum(), apag.sum(), p[enc].sum(), enc.sum()]
    edad = R[:, 2] * PASO_MIN
    clave = R[:, 0] * 100000 + R[:, 1]
    con_ant = np.isin(clave, clave[edad >= ANTIGUO_MIN])
    nuevo = (edad < NUEVO_MIN) & con_ant
    antiguo = (edad >= ANTIGUO_MIN) & np.isin(clave, clave[nuevo])
    intermedio = (edad >= NUEVO_MIN) & (edad < ANTIGUO_MIN) & np.isin(clave, clave[nuevo])
    out = dict(parametros=dict(union=UNION, entorno=ENTORNO, min_columnas=MIN_COLUMNAS), pasos=len(set(clave[nuevo])),
               n_nuevos=int(nuevo.sum()), n_intermedios=int(intermedio.sum()), n_antiguos=int(antiguo.sum()),
               columnas_nuevos=float(np.median(R[nuevo, 3])), columnas_antiguos=float(np.median(R[antiguo, 3])),
               modelos={})
    for j, k in enumerate(claves):
        e = R[:, 5 + j]
        rn = e[nuevo].sum() / R[nuevo, 4].sum()
        ri = e[intermedio].sum() / R[intermedio, 4].sum()
        ra = e[antiguo].sum() / R[antiguo, 4].sum()
        por_torm = []
        for s in range(len(torm)):
            n_, a_ = nuevo & (R[:, 0] == s), antiguo & (R[:, 0] == s)
            por_torm.append((e[n_].sum() / R[n_, 4].sum()) / (e[a_].sum() / R[a_, 4].sum())
                            if n_.any() and a_.any() else float("nan"))
        c = cols[k]
        out["modelos"][k] = dict(
            nuevos_detectados=float((e[nuevo] > 0).mean()), intermedios_detectados=float((e[intermedio] > 0).mean()),
            antiguos_detectados=float((e[antiguo] > 0).mean()), est_sim_nuevos=float(rn),
            est_sim_intermedios=float(ri), est_sim_antiguos=float(ra), cociente=float(rn / ra),
            cociente_por_tormenta=[float(x) for x in por_torm], apagadas_con_actividad=float(c[0] / c[1]),
            encendidas_detectadas=float(c[2] / c[3]))
    return out


def fmt(x, d):
    return "—" if x != x else f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def comparativo():
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)     # cocientes 0/0 en casos vacíos: quedan como NaN en las tablas
    titulo("COMPARATIVO (Capítulo 6)")
    dir_c = f"{SALIDA}/comparativo"
    os.makedirs(dir_c, exist_ok=True)
    nombres, EST, archivos, REAL = {}, {}, None, None
    for exp in EXPERIMENTOS:
        ruta = f"{SALIDA}/predicciones/pred_{exp}.npz"
        if not os.path.exists(ruta):
            print(f"(falta {ruta}: {exp} queda afuera)")
            continue
        z = np.load(ruta)
        a = [str(x) for x in z["archivos"]]
        if archivos is None:
            archivos, REAL = a, z["y_real"]
        elif a != archivos or not np.array_equal(z["y_real"], REAL):
            print(f"AVISO: {exp} tiene otras muestras u otro valor simulado que {next(iter(EST))}; queda afuera")
            continue
        EST[exp], nombres[exp] = z["pred"], NOMBRES[exp]
    if not EST:
        print("No hay estimaciones guardadas (paso 'predicciones'): no hay comparativo.")
        return
    for ruta in args.previos:
        if not os.path.exists(ruta):
            continue
        z = np.load(ruta)
        a = [str(x) for x in z["archivos"]]
        claves = [k for k in PREVIOS if k in z.files and k not in EST]
        if not claves:
            continue
        if sorted(a) != sorted(archivos):
            print(f"AVISO: {ruta} tiene otras muestras ({len(a)}); no lo uso")
            continue
        orden = np.array([a.index(n) for n in archivos]) if a != archivos else np.arange(len(a))
        dif = int((z["y_real"][orden] != REAL).sum())
        if dif:
            print(f"AVISO: el valor simulado de {ruta} difiere en {dif} columnas; no lo uso")
            continue
        for k in claves:
            EST[k], nombres[k] = z[k][orden], PREVIOS[k]
            print(f"Agrego {PREVIOS[k]} (de {ruta})")
    torm = tormentas(archivos)
    print(f"{len(archivos)} muestras, {len(torm)} tormentas: " + ", ".join(f"{t} ({b - a})" for a, b, t in torm))
    orden_mod = [k for k in list(PREVIOS) + list(EXPERIMENTOS) if k in EST]

    # --- Tablas 6.1 y 6.2 ---
    filas = []
    for k in orden_mod:
        P = EST[k]
        filas.append(dict(modelo=nombres[k], clave=k, conjunto="completo",
                          **metricas(REAL, P, fss_cfg=((15, 3), (30, 3)))))
        for a, b, t in torm:
            filas.append(dict(modelo=nombres[k], clave=k, conjunto=t,
                              **metricas(REAL[a:b], P[a:b], fss_cfg=((15, 3), (30, 3)))))
        print(f"  métricas {nombres[k]} listas", flush=True)
    tab = pd.DataFrame(filas)
    tab.to_csv(f"{dir_c}/tabla_metricas.csv", index=False)
    cols = [("MSE", 2), ("RMSE", 2), ("MAE", 2), ("SSIM", 3), ("R2", 3), ("sesgo", 2), ("POD", 3), ("FAR", 3),
            ("CSI", 3), ("FSS_u15_v3", 2), ("FSS_u30_v3", 2)]
    with open(f"{dir_c}/tabla_metricas.tex", "w", encoding="utf-8") as f:
        for conj in ["completo"] + [t for _, _, t in torm]:
            f.write(f"% {conj}\n")
            for _, r in tab[tab["conjunto"] == conj].iterrows():
                f.write(f"{r['modelo']} & " + " & ".join(fmt(r[c], d) for c, d in cols) + " \\\\\n")
    pd.set_option("display.width", 250)
    print("\nConjunto de validación completo (Tabla 6.1):")
    print(tab[tab["conjunto"] == "completo"][["modelo"] + [c for c, _ in cols]].round(3).to_string(index=False))

    # --- FSS con todos los umbrales y vecindarios (Figura 6.1) ---
    cfg = tuple((u, v) for u in (1, 5, 15, 30) for v in (1, 3, 5, 15))
    fss = pd.DataFrame([dict(modelo=nombres[k], **{c: x for c, x in metricas(REAL, EST[k], ssim=False, fss_cfg=cfg)
                                                   .items() if c.startswith("FSS")}) for k in orden_mod])
    fss.to_csv(f"{dir_c}/fss_umbrales_vecindarios.csv", index=False)

    # --- CSI por paso de tiempo (Figura 6.2) ---
    def csi_paso(P):
        out = np.full(len(REAL), np.nan)
        for t, (y, p) in enumerate(zip(REAL, P)):
            act = (y > 0) | (p > 0)
            if act.any():
                out[t] = ((y > 0) & (p > 0)).sum() / act.sum()
        return out

    def media_movil(x, n=15):
        ok = ~np.isnan(x)
        num = np.convolve(np.where(ok, x, 0), np.ones(n), "same")
        den = np.convolve(ok.astype(float), np.ones(n), "same")
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    serie = pd.DataFrame(dict(archivo=archivos, tormenta=sum([[t] * (b - a) for a, b, t in torm], []),
                              actividad_total_simulada=REAL.reshape(len(REAL), -1).sum(1, dtype=np.int64)))
    res_csi = []
    for k in orden_mod:
        c = csi_paso(EST[k])
        serie[f"csi_{k}"] = c
        sm = np.concatenate([media_movil(c[a:b]) for a, b, _ in torm])
        v = sm[~np.isnan(sm)]
        res_csi.append(dict(modelo=nombres[k], suavizado_entre_06_y_08=float(((v >= 0.6) & (v <= 0.8)).mean()),
                            suavizado_menor_02=float((v < 0.2).mean()),
                            **{f"media_{t}": float(np.nanmean(c[a:b])) for a, b, t in torm}))
    serie.to_csv(f"{dir_c}/csi_por_paso.csv", index=False)
    pd.DataFrame(res_csi).to_csv(f"{dir_c}/resumen_csi.csv", index=False)

    # --- distribución de columnas y cocientes de sumas (Figura 6.3 y texto) ---
    lo, hi = np.log(0.1), np.log(150.1)
    hist = {"WRF-ELEC": np.bincount(REAL.ravel(), minlength=256)}
    res_dist = []
    for k in orden_mod:
        P = EST[k]
        h = np.bincount(P.ravel(), minlength=256)
        hist[nombres[k]] = h
        hy = hist["WRF-ELEC"]
        sb = yb = nb = ynb = 0.0
        for y, p in zip(REAL, P):
            amb = (y > 0) & (p > 0)
            yv, pv = y[amb].astype(np.float64), p[amb].astype(np.float64)
            sb += pv.sum()
            yb += yv.sum()
            nb += ((np.log(pv + 0.1) - lo) / (hi - lo)).sum()
            ynb += ((np.log(yv + 0.1) - lo) / (hi - lo)).sum()
        tot = lambda M: np.array([m.sum(dtype=np.int64) for m in M], float)
        sY, sP = tot(REAL), tot(P)
        res_dist.append(dict(
            modelo=nombres[k], cobertura_1_99=h[1:100].sum() / hy[1:100].sum(),
            cobertura_30_99=h[30:100].sum() / hy[30:100].sum(), cobertura_100_149=h[100:150].sum() / hy[100:150].sum(),
            columnas_ge_100=int(h[100:].sum()), columnas_150=int(h[150]), maximo=int(np.nonzero(h)[0].max()),
            suma_est_sim_ambos_activos=sb / yb, suma_est_sim_ambos_activos_normalizada=nb / ynb,
            est_sim_total=sP.sum() / sY.sum(), corr_serie_total=float(np.corrcoef(sY, sP)[0, 1]),
            **{f"est_sim_{t}": sP[a:b].sum() / sY[a:b].sum() for a, b, t in torm},
            **{f"corr_{t}": float(np.corrcoef(sY[a:b], sP[a:b])[0, 1]) for a, b, t in torm}))
    hy = hist["WRF-ELEC"]
    res_dist.insert(0, dict(modelo="WRF-ELEC", columnas_ge_100=int(hy[100:].sum()), columnas_150=int(hy[150]),
                            maximo=int(np.nonzero(hy)[0].max())))
    pd.DataFrame(hist).to_csv(f"{dir_c}/distribucion_columnas.csv", index_label="LIGHTDENS")
    pd.DataFrame(res_dist).to_csv(f"{dir_c}/distribucion_resumen.csv", index=False)

    # --- núcleos (Tabla 6.3) ---
    nuc = nucleos(REAL, {k: EST[k] for k in orden_mod}, archivos)
    for k in nuc["modelos"]:
        nuc["modelos"][k]["nombre"] = nombres[k]
    json.dump(nuc, open(f"{dir_c}/nucleos.json", "w"), indent=1, ensure_ascii=False)
    pd.DataFrame([dict(modelo=v["nombre"], **{c: x for c, x in v.items() if c not in ("nombre", "cociente_por_tormenta")})
                  for v in nuc["modelos"].values()]).to_csv(f"{dir_c}/nucleos.csv", index=False)

    # --- campo efectivo, costo e importancia por permutación (modelos nuevos) ---
    for nombre_j, archivo in (("campo_efectivo", "campo_efectivo.json"), ("costo", "costo.json")):
        filas = []
        for exp in EXPERIMENTOS:
            r = f"{SALIDA}/{exp}/{archivo}"
            if os.path.exists(r):
                d = json.load(open(r))
                filas.append(pd.json_normalize(d, sep="_").iloc[0].to_dict())
        if filas:
            pd.DataFrame(filas).to_csv(f"{dir_c}/{nombre_j}.csv", index=False)
    for exp in EXPERIMENTOS:
        r = f"{SALIDA}/{exp}/pfi.csv"
        if os.path.exists(r):
            pd.read_csv(r).to_csv(f"{dir_c}/pfi_{exp}.csv", index=False)
    print(f"\nTablas en {dir_c}/: " + ", ".join(sorted(os.listdir(dir_c))))


# =====================================================================================================================
# 5) Programa principal
# =====================================================================================================================
def hecho(exp, paso):
    return f"{SALIDA}/{exp}/.hecho_{paso}"


if args._tormenta:                  # proceso hijo de paso_animaciones: una sola tormenta y termina
    ctx = preparar(args.exp[0], chequear=False)
    activar(ctx)
    solo_tormenta(args._tormenta)
    G["animar_reconstruccion_por_tormenta"](ctx["modelo"], ctx["val_ds"], nombre_modelo=ctx["nombre"])
    sys.exit(0)

errores = []
if not args.solo_comparativo:
    for exp in args.exp:
        pasos = [p for p in args.pasos if p != "pfi" or exp in args.pfi]
        pendientes = [p for p in pasos if args.rehacer or not os.path.exists(hecho(exp, p))]
        if not pendientes:
            print(f"{exp}: todos los pasos pedidos ya están hechos")
            continue
        titulo(f"{NOMBRES[exp]} ({exp}) | pasos: {', '.join(pendientes)}")
        try:
            ctx = preparar(exp)
        except Exception:
            traceback.print_exc()
            errores.append((exp, "carga"))
            continue
        for paso in pendientes:
            titulo(f"{exp} | {paso}")
            t0 = time.time()
            try:
                activar(ctx)
                FUNCIONES[paso](ctx)
                plt.close("all")
                open(hecho(exp, paso), "w").write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
                print(f"[{exp} | {paso}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)
            except Exception:
                traceback.print_exc()
                plt.close("all")
                errores.append((exp, paso))
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

if not args.sin_comparativo:
    try:
        comparativo()
    except Exception:
        traceback.print_exc()
        errores.append(("comparativo", ""))

titulo("FIN")
if errores:
    print("Fallaron (el resto quedó hecho; corregí y volvé a correr el mismo comando, sigue desde acá):")
    for e, p in errores:
        print(f"  - {e} {p}")
    sys.exit(1)
print("Todo listo. Mandame ../resultados_t16/comparativo/ (y evaluar_t16.log); los ../resultados_<modelo>.zip "
      "son para el repo.")
