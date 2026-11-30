# -*- coding: utf-8 -*-
"""PCA sobre las cuatro variables escaladas: varianza explicada, figura en 2D y
comprobación de que agrupar sobre los componentes da los mismos clusters.

Autores: Juan Esteban Martinez y Juan David Cuartas.

Uso (después de tarea8_main.py):
    python src/tarea8_pca.py [data/sol_objects_corregido.xlsx] [resultados]
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tarea8_lib import load_corregido, build_features, kmeans, ward_linkage, cut_tree

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
PATH = args[0] if args else os.path.join(RAIZ, "data", "sol_objects_corregido.xlsx")
OUT = args[1] if len(args) > 1 else os.path.join(RAIZ, "resultados")
SEED = 42

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e9e9e9"
for f in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.facecolor": "white"})

d, _, _ = load_corregido(PATH)
X, _ = build_features(d)
y = d.orbit_type.to_numpy()
pca = PCA().fit(X)
ve = pca.explained_variance_ratio_
P = pca.transform(X)

lab = kmeans(X, 3, seed=SEED)[0]
# nombre de cada cluster según la mediana de a y de R
med = {c: (np.median(d.semimajorAxis[lab == c]), np.median(d.meanRadius[lab == c])) for c in range(3)}
grande = max(med, key=lambda c: med[c][1]); irreg = max((c for c in med if c != grande), key=lambda c: med[c][0])
reg = [c for c in range(3) if c not in (grande, irreg)][0]
nombres = {irreg: ("Satélites irregulares", BLUE), reg: ("Satélites regulares", ORANGE), grande: ("Planetas, enanos y lunas grandes", AQUA)}

res = {"varianza_explicada": ve.round(4).tolist(), "acumulada": np.cumsum(ve).round(4).tolist(),
       "cargas": {f"PC{i+1}": dict(zip(["a", "e", "R", "M"], pca.components_[i].round(3).tolist())) for i in range(4)},
       "agrupar_sobre_componentes": {}}
base_w = cut_tree(ward_linkage(X), 3)
for m in (4, 3, 2):
    S = P[:, :m]
    l = kmeans(S, 3, seed=SEED)[0]
    w = cut_tree(ward_linkage(S), 3)
    res["agrupar_sobre_componentes"][str(m)] = dict(
        varianza=round(float(ve[:m].sum()), 4), kmeans_tamanos=sorted(np.bincount(l).tolist()),
        kmeans_ari_vs_original=round(ari(lab, l), 3), kmeans_ari_vs_orbit=round(ari(y, l), 3),
        ward_tamanos=sorted(np.bincount(w).tolist()), ward_ari_vs_original=round(ari(base_w, w), 3),
        ward_ari_vs_orbit=round(ari(y, w), 3))
json.dump(res, open(os.path.join(OUT, "pca.json"), "w"), indent=1, ensure_ascii=False)


def etiqueta(ax, nombre, off=(6, 6)):
    i = d.index[d.eName == nombre][0]
    ax.annotate(nombre, (P[i, 0], P[i, 1]), xytext=off, textcoords="offset points", fontsize=8.5,
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")], zorder=7)


fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw=dict(wspace=0.12), sharex=True, sharey=True)
for c, (nom, col) in nombres.items():
    m = lab == c
    ax[0].scatter(P[m, 0], P[m, 1], s=34, color=col, edgecolor="white", lw=.6, label=f"{nom} (n = {m.sum()})", zorder=3)
for v, nom, col in ((1, "orbit_type 1 (orbita un planeta)", BLUE), (0, "orbit_type 0 (orbita el Sol)", ORANGE)):
    m = y == v
    ax[1].scatter(P[m, 0], P[m, 1], s=34, color=col, edgecolor="white", lw=.6, label=f"{nom} (n = {m.sum()})", zorder=3)
ax[0].set_title("Coloreado por K-Means (k = 3)"); ax[1].set_title("Coloreado por orbit_type")
for a in ax:
    a.set_xlabel(f"PC1 ({ve[0]*100:.1f} % de la varianza)")
    a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
ax[0].set_ylabel(f"PC2 ({ve[1]*100:.1f} % de la varianza)")
for n, off in (("Jupiter", (6, 4)), ("Earth", (6, -10)), ("Pluto", (6, -10)), ("Ganymede", (-56, 10)), ("Titan", (-38, -16)), ("Eros", (6, 6)), ("Himalia", (6, 4))):
    if (d.eName == n).any():
        for a in ax: etiqueta(a, n, off)
fig.text(0.01, -0.26, f"Los dos primeros componentes conservan el {(ve[0]+ve[1])*100:.1f} % de la varianza de las cuatro variables escaladas.",
         fontsize=9, color=MUTED)
fig.savefig(os.path.join(OUT, "fig11_pca.png")); plt.close(fig)
print(json.dumps(res, indent=1, ensure_ascii=False))
