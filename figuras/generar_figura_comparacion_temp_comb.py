# -*- coding: utf-8 -*-
"""
Figura de la monografía con un paso de tiempo de cada tormenta de
validación: WRF-ELEC y las estimaciones de los cuatro modelos
(img/temp_comb_comparacion_reconstrucciones.pdf).

Uso (desde la carpeta de la monografía):
    python3 figuras/generar_figura_comparacion_temp_comb.py

Lee figuras/datos/resultados_validacion.npz con las claves
archivos, y_real, pred_ext_ultima, pred_comb_clip, pred_temp y
pred_comb_kvar (esta última es la Temp Ext Clip U-Net Comb V2.1,
que exporta notebooks/evaluar_t16.py en
resultados_t16/predicciones/pred_comb_kvar.npz, clave "pred").
Guarda los recortes en figuras/datos/reconstrucciones_temp_comb.npz
para poder regenerar la figura sin el archivo grande.

Los instantes se eligieron entre el 30 % de los pasos de tiempo
con más actividad de cada tormenta, buscando aquellos en que la
Temp Ext Clip U-Net Comb V2.1 supera al resto en CSI y en MSE.
Requiere figuras/datos/limites_provincias.npz
(figuras/preparar_limites.py).
"""
import datetime as dt
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif",
                   "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 300,
})
INK, MUTED, LIGHT = "#222222", "#8a8a85", "#f4f4f2"
ORANGE, DORANGE = "#eb6834", "#7a2a0a"
SEQ_RAYOS = LinearSegmentedColormap.from_list(
    "rayos", [LIGHT, ORANGE, DORANGE])

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "img")
LIM = np.load(os.path.join(HERE, "datos", "limites_provincias.npz"))
M_N = 297
MITAD = 47

# 14/12/2018 05:36, 29/01/2019 21:32, 10/02/2019 05:28 (tormenta del
# 9 de febrero) y 04/03/2019 21:12 UTC
INSTANTES = ("2018-12-14_05-36-00", "2019-01-29_21-32-00",
             "2019-02-10_05-28-00", "2019-03-04_21-12-00")
COLS = [("y_real", "WRF-ELEC"),
        ("pred_ext_ultima", "Ext Clip\nU-Net FACL"),
        ("pred_comb_clip", "Ext Clip\nU-Net Comb V2.1"),
        ("pred_temp", "Temp Ext Clip\nU-Net FACL"),
        ("pred_comb_kvar", "Temp Ext Clip\nU-Net Comb V2.1")]


def recortes():
    from scipy.ndimage import gaussian_filter
    chico = os.path.join(HERE, "datos", "reconstrucciones_temp_comb.npz")
    if os.path.exists(chico):
        return dict(np.load(chico))
    D = np.load(os.path.join(HERE, "datos", "resultados_validacion.npz"))
    arch = [str(a) for a in D["archivos"]]
    datos = {c: D[c] for c, _ in COLS}
    out = {c: [] for c, _ in COLS}
    out["archivos"], out["origen"] = [], []
    for ins in INSTANTES:
        k = next(i for i, a in enumerate(arch) if ins in a)
        g = gaussian_filter(datos["y_real"][k].astype(float), 6)
        cy, cx = np.unravel_index(g.argmax(), g.shape)
        cy = min(max(cy, MITAD), M_N - MITAD)
        cx = min(max(cx, MITAD), M_N - MITAD)
        for c, _ in COLS:
            out[c].append(datos[c][k][cy - MITAD:cy + MITAD,
                                      cx - MITAD:cx + MITAD])
        out["archivos"].append(arch[k])
        out["origen"].append((cy - MITAD, cx - MITAD))
    out = {c: np.array(v) for c, v in out.items()}
    np.savez_compressed(chico, **out)
    return out


def main():
    R = recortes()
    fig = plt.figure(figsize=(6.8, 5.75))
    gs = fig.add_gridspec(5, 5, height_ratios=[1, 1, 1, 1, 0.05],
                          wspace=0.06, hspace=0.08, left=0.07,
                          right=0.99, top=0.93, bottom=0.07)
    im = None
    for i in range(len(R["archivos"])):
        t = dt.datetime.strptime(str(R["archivos"][i])[11:30],
                                 "%Y-%m-%d_%H-%M-%S")
        fy, fx = [int(v) for v in R["origen"][i]]
        for j, (c, nom) in enumerate(COLS):
            ax = fig.add_subplot(gs[i, j])
            n = R[c][i].shape[0]
            im = ax.imshow(R[c][i], origin="lower", cmap=SEQ_RAYOS,
                           vmin=0, vmax=150, interpolation="nearest",
                           extent=(fx - 0.5, fx + n - 0.5,
                                   fy - 0.5, fy + n - 0.5))
            xl, yl = ax.get_xlim(), ax.get_ylim()
            ax.plot(LIM["x"], LIM["y"], color="#6f6f6a", lw=0.45,
                    solid_joinstyle="round", zorder=2)
            ax.set_xlim(xl)
            ax.set_ylim(yl)
            ax.set_xticks([])
            ax.set_yticks([])
            for lado in ax.spines.values():
                lado.set_color(MUTED)
                lado.set_linewidth(0.5)
            if i == 0:
                ax.set_title(nom, fontsize=7, color=INK, pad=3,
                             linespacing=1.15)
            if j == 0:
                ax.set_ylabel(t.strftime("%d/%m/%Y\n%H:%M UTC"),
                              fontsize=7, color=INK, labelpad=3)
    cax = fig.add_subplot(gs[4, 1:4])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.locator = mpl.ticker.MaxNLocator(7)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=7.5, length=2.5, width=0.4,
                      labelcolor=MUTED)
    cb.outline.set_visible(False)
    cb.set_label("LIGHTDENS", fontsize=8, color=MUTED, labelpad=2)
    ruta = os.path.join(OUT, "temp_comb_comparacion_reconstrucciones.pdf")
    fig.savefig(ruta, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("OK", ruta)


if __name__ == "__main__":
    main()
