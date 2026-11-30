# -*- coding: utf-8 -*-
"""Tarea 8 completa: limpieza, K-Means, Ward, LDA y SVM sobre sol_objects.

Autores: Juan Esteban Martinez y Juan David Cuartas.

Uso (desde la raíz del repo):
    python src/tarea8_main.py [data/sol_objects_corregido.xlsx] [resultados]

Sin argumentos lee data/sol_objects_corregido.xlsx y escribe en resultados/
(tarda unos 4 minutos, casi todo por la validación cruzada anidada).
data/sol_objects.ods es el archivo original; solo se usa para describir sus
errores y para los escenarios sin limpiar de la Pregunta 1.
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, cophenet, linkage
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score, silhouette_samples
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SKLDA
from sklearn.svm import SVC
from tarea8_lib import *

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
PATH = _args[0] if len(_args) > 0 else os.path.join(_RAIZ, "data", "sol_objects_corregido.xlsx")
OUT = _args[1] if len(_args) > 1 else os.path.join(_RAIZ, "resultados")
ORIGINAL = os.path.join(_RAIZ, "data", "sol_objects.ods")
for _p in (PATH, ORIGINAL):
    if not os.path.exists(_p):
        sys.exit(f"No encuentro el archivo de datos: {_p}")
os.makedirs(OUT, exist_ok=True)
SEED = 42

# ----------------------------- estilo de las figuras ------------------------
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID, LIGHT_B, LIGHT_O = "#191919", "#666666", "#e9e9e9", "#dcebfb", "#fde3d3"
CL = [BLUE, ORANGE, AQUA, VIOLET]
for _f in glob.glob("/usr/share/fonts/opentype/inter/Inter-*.otf"):
    fm.fontManager.addfont(_f)
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 10.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def etiqueta(ax, nombre, xy, off=(6, 6), txt=None, size=8.5):
    """Nombre de un cuerpo junto a su punto, con halo blanco para que se lea sobre los puntos."""
    import matplotlib.patheffects as pe
    ax.annotate(txt or nombre, xy, xytext=off, textcoords="offset points", fontsize=size, color=INK,
                path_effects=[pe.withStroke(linewidth=2.6, foreground="white")], zorder=7)


def guardar(fig, nombre):
    fig.savefig(f"{OUT}/{nombre}.png"); plt.close(fig)


R = {}                                         # resultados -> results.json

# =============================== PASO 1 ======================================
# Datos corregidos (hojas 'lunas' y 'no_lunas') y, aparte, el archivo original.
d, rep, _tabla = load_corregido(PATH)
raw = load_raw(ORIGINAL)
_orig = raw.copy()
R["archivo_original"] = dict(
    n=len(_orig), e_ge_1=int((_orig.eccentricity >= 1).sum()), radio_33=int((_orig.meanRadius == R_SENTINEL).sum()),
    masa_2_4e16=int((_orig.mass_kg == M_SENTINEL).sum()), a_cero=int((_orig.semimajorAxis <= 0).sum()),
    clase0=int((_orig.orbit_type == 0).sum()), clase1=int((_orig.orbit_type == 1).sum()))
X, stats = build_features(d)
y = d.orbit_type.values
R["limpieza"] = rep
R["stats"] = {"media": stats[0].tolist(), "desv": stats[1].tolist()}
_a_sat, _a_hel = d.semimajorAxis[y == 1], d.semimajorAxis[y == 0]
R["umbral_a"] = dict(max_satelite=float(_a_sat.max()), nombre_max_satelite=d.eName[y == 1][_a_sat.idxmax()],
                     min_heliocentrico=float(_a_hel.min()), nombre_min_heliocentrico=d.eName[y == 0][_a_hel.idxmin()])

# Figura 1: efecto del logaritmo y del Z-score
fig, ax = plt.subplots(2, 4, figsize=(12.5, 5.6))
tit = ["Semieje mayor a (km)", "Excentricidad e", "Radio medio R (km)", "Masa M (kg)"]
for j in range(4):
    v = d[FEATURES[j]].to_numpy()
    ax[0, j].hist(v, bins=30, color=BLUE, edgecolor="white", linewidth=.5)
    ax[0, j].set_title(tit[j], fontsize=10.5)
    ax[1, j].hist(X[:, j], bins=30, color=ORANGE, edgecolor="white", linewidth=.5)
    ax[1, j].set_xlabel("z-score" + ("" if j == 1 else " de log10"))
    ax[0, j].ticklabel_format(axis="x", style="sci", scilimits=(-2, 3)) if j != 1 else None
ax[0, 0].set_ylabel("Valores originales\n(n.º de cuerpos)"); ax[1, 0].set_ylabel("Tras log10 y z-score\n(n.º de cuerpos)")
fig.suptitle(f"La escala original esconde a casi todos los cuerpos; el logaritmo los abre ({len(d)} cuerpos)", x=0.01, ha="left",
             fontsize=12.5, fontweight="bold", y=1.0)
fig.tight_layout(); guardar(fig, "fig01_escalado")

# =============================== PASO 2 ======================================
ks = np.arange(1, 11)
res = [kmeans(X, k, seed=SEED) for k in ks]
J = np.array([r[2] for r in res])
sil = np.array([np.nan] + [silhouette_score(X, res[k - 1][0]) for k in ks[1:]])
p1, p2 = np.array([1, J[0]]), np.array([10, J[-1]]); v = p2 - p1
chord = np.array([abs(v[0] * (j - p1[1]) - v[1] * (k - p1[0])) / np.linalg.norm(v) for k, j in zip(ks, J)])
K_OPT = int(ks[np.argmax(chord)])
R["codo"] = {"J": J.round(2).tolist(), "silhouette": np.round(sil, 3).tolist(),
             "k_codo_cuerda": K_OPT, "k_silhouette": int(ks[1:][np.nanargmax(sil[1:])])}
sk_J = [KMeans(k, n_init=30, random_state=0).fit(X).inertia_ for k in ks]
R["validacion_kmeans_max_dif_inercia"] = float(np.max(np.abs(J - np.array(sk_J))))

# Figura 2: codo y silueta
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1))
ax[0].plot(ks, J, "-o", color=BLUE, ms=6, lw=2)
ax[0].plot(K_OPT, J[K_OPT - 1], "o", ms=15, mfc="none", mec=ORANGE, mew=2.2)
ax[0].annotate(f"codo: k = {K_OPT}\nWCSS = {J[K_OPT-1]:.0f}", (K_OPT, J[K_OPT - 1]), xytext=(K_OPT + 1.1, J[K_OPT - 1] + 190),
               fontsize=10, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
for k_, j_ in zip(ks, J):
    if k_ in (1, 2, 4, 10):
        ax[0].annotate(f"{j_:.0f}", (k_, j_), xytext=(5, 8), textcoords="offset points", fontsize=8.5, color=MUTED)
ax[0].set_xlabel("Número de clusters k"); ax[0].set_ylabel("Inercia (WCSS)"); ax[0].set_xticks(ks)
ax[0].set_title("Método del codo")
ax[1].plot(ks[1:], sil[1:], "-o", color=AQUA, ms=6, lw=2)
kb = int(ks[1:][np.nanargmax(sil[1:])])
ax[1].plot(kb, sil[kb - 1], "o", ms=15, mfc="none", mec=ORANGE, mew=2.2)
ax[1].annotate(f"máximo: k = {kb}\nsilueta = {sil[kb-1]:.3f}", (kb, sil[kb - 1]), xytext=(kb + 1.3, sil[kb - 1] - .022),
               fontsize=10, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
ax[1].set_xlabel("Número de clusters k"); ax[1].set_ylabel("Silueta media"); ax[1].set_xticks(ks)
ax[1].set_title("Coeficiente de silueta")
fig.tight_layout(); guardar(fig, "fig02_codo")

km = {}
for k in (2, 3, 4):
    lab, C, j = res[k - 1]
    # etiquetas ordenadas por tamaño descendente para reproducibilidad de la descripción
    order = np.argsort(-np.bincount(lab, minlength=k)); remap = {o: i for i, o in enumerate(order)}
    lab = np.array([remap[l] for l in lab]); C = C[order]
    d[f"km{k}"] = lab
    tab = pd.crosstab(y, lab)
    prof = d.groupby(f"km{k}").agg(n=("eName", "size"), a_mediana_km=("semimajorAxis", "median"),
                                   R_mediana_km=("meanRadius", "median"), M_mediana_kg=("mass_kg", "median"),
                                   e_mediana=("eccentricity", "median"), n_orbit0=("orbit_type", lambda s: int((s == 0).sum())))
    km[k] = dict(ari=float(ARI(y, lab)), cross=tab.values.tolist(), centroides_z=C.round(3).tolist(),
                 perfil=prof.reset_index().to_dict("records"), inercia=float(j))
R["kmeans"] = km
key = ["Ganymede", "Titan", "Callisto", "Io", "Triton", "Mercury", "Mars", "Earth", "Pluto", "Uranus", "Moon", "Phobos"]
R["kmeans_cuerpos_clave"] = {k: {n: int(d.loc[d.eName == n, f"km{k}"].iloc[0]) for n in key if (d.eName == n).any()} for k in (2, 3, 4)}
R["kmeans_miembros"] = {k: {int(c): d.eName[d[f"km{k}"] == c].tolist() for c in range(k)} for k in (2, 3, 4)}



def nombrar(df, col):
    """Nombre físico de cada cluster a partir de sus medianas (radio más chico = irregulares, a más chico = regulares)."""
    g = df.groupby(col).agg(R=("meanRadius", "median"), a=("semimajorAxis", "median"))
    irr = g.R.idxmin(); reg = g.drop(irr).a.idxmin(); resto = [c for c in g.index if c not in (irr, reg)][0]
    return {irr: "Satélites irregulares", reg: "Satélites regulares", resto: "Planetas, enanos y lunas grandes"}


NOM3 = nombrar(d, "km3")
R["nombres_clusters_k3"] = {int(k): v for k, v in NOM3.items()}
lab3 = d.km3.values
C3 = np.array(km[3]["centroides_z"])

# Figura 3: K-Means con k = 3 en dos planos
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.0))
for c in range(3):
    m = lab3 == c
    ax[0].scatter(X[m, 0], X[m, 3], s=34, color=CL[c], alpha=.9, edgecolor="white", lw=.6, label=f"{NOM3[c]} (n = {m.sum()})", zorder=3)
    ax[1].scatter(X[m, 1], X[m, 2], s=34, color=CL[c], alpha=.9, edgecolor="white", lw=.6, zorder=3)
for a_, (i1, i2) in zip(ax, [(0, 3), (1, 2)]):
    a_.scatter(C3[:, i1], C3[:, i2], marker="X", s=190, c=INK, edgecolor="white", lw=1.2, zorder=6)
for n, off in [("Jupiter", (-10, 9)), ("Earth", (7, -3)), ("Mercury", (-52, 0)), ("1 Ceres", (7, -12)), ("Ganymede", (-66, -8)),
               ("Titan", (-14, 12)), ("Himalia", (7, 4)), ("Pluto", (9, -12)), ("433 Eros", (-4, -15))]:
    if (d.eName == n).any():
        i = d.index[d.eName == n][0]; etiqueta(ax[0], n, (X[i, 0], X[i, 3]), off, n.split(" ", 1)[-1] if n[0].isdigit() else n)
for n, off in [("Jupiter", (7, 4)), ("Ganymede", (6, -12)), ("Himalia", (6, 5)), ("Earth", (6, -3))]:
    i = d.index[d.eName == n][0]; etiqueta(ax[1], n, (X[i, 1], X[i, 2]), off)
ax[0].set_xlabel("distancia al cuerpo central: z de log10(a)"); ax[0].set_ylabel("masa: z de log10(M)")
ax[0].set_title("Semieje mayor y masa"); ax[0].legend(loc="upper left", fontsize=9, markerscale=1.1, handletextpad=.3)
ax[1].set_xlabel("excentricidad: z de e"); ax[1].set_ylabel("radio: z de log10(R)"); ax[1].set_title("Excentricidad y radio")
fig.text(0.012, -0.02, "La X negra marca el centroide de cada cluster.", fontsize=9, color=MUTED)
fig.tight_layout(); guardar(fig, "fig03_kmeans")

# Figura 3b: silueta de cada cuerpo con k = 3
s_i = silhouette_samples(X, lab3)
R["silueta_k3"] = {NOM3[c]: round(float(s_i[lab3 == c].mean()), 3) for c in range(3)}
R["silueta_k3_negativas"] = int((s_i < 0).sum())
fig, a = plt.subplots(figsize=(7.4, 5.2))
y0 = 0
for c in range(3):
    v = np.sort(s_i[lab3 == c])
    a.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=CL[c], edgecolor="white", linewidth=.3)
    _nm = "Planetas, enanos\ny lunas grandes" if c == 2 else NOM3[c]
    a.text(-0.05, y0 + len(v) / 2, f"{_nm}\n(n = {len(v)}, media {v.mean():.2f})",
           ha="right", va="center", fontsize=9)
    y0 += len(v) + 6
a.axvline(s_i.mean(), color=INK, ls="--", lw=1.1); a.set_ylim(0, y0 + 14); a.text(s_i.mean() + .012, y0 + 8, f"media global = {s_i.mean():.3f}", fontsize=9.5, va="center")
a.set_xlim(-0.2, 1.0); a.set_yticks([]); a.set_xlabel("Silueta del cuerpo"); a.grid(axis="y", visible=False)
a.set_title("Silueta de cada cuerpo con k = 3")
fig.tight_layout(); guardar(fig, "fig03b_silueta")

# Figura 3c: composición de cada cluster según orbit_type (k = 2, 3 y 4)
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6), sharex=False)
for a_, k in zip(ax, (2, 3, 4)):
    tab = pd.crosstab(d[f"km{k}"], y).reindex(columns=[0, 1], fill_value=0)
    for c in range(k):
        n1, n0 = tab.loc[c, 1], tab.loc[c, 0]
        a_.barh(c, n1, color=BLUE, edgecolor="white", linewidth=1.5, height=.7)
        a_.barh(c, n0, left=n1, color=ORANGE, edgecolor="white", linewidth=1.5, height=.7)
        if n1 > 12: a_.text(n1 / 2, c, str(n1), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        if n0 > 12: a_.text(n1 + n0 / 2, c, str(n0), ha="center", va="center", color=INK, fontsize=10, fontweight="bold")
        elif n0 > 0: a_.text(n1 + n0 + 3, c, str(n0), ha="left", va="center", color=INK, fontsize=10, fontweight="bold")
    a_.set_yticks(range(k)); a_.set_yticklabels([f"cluster {c}" for c in range(k)]); a_.invert_yaxis(); a_.grid(axis="y", visible=False)
    a_.set_title(f"k = {k}  ·  ARI = {km[k]['ari']:.2f}"); a_.set_xlabel("n.º de cuerpos"); a_.set_xlim(0, 125)
fig.legend(handles=[Patch(color=BLUE, label="orbit_type 1 (orbita un planeta)"), Patch(color=ORANGE, label="orbit_type 0 (orbita el Sol)")],
           loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(); guardar(fig, "fig03c_clusters_vs_orbit")
Z = ward_linkage(X)
Zs = linkage(X, "ward")
R["validacion_ward_max_dif_altura"] = float(np.abs(Z[:, 2] - Zs[:, 2]).max())
n = len(X)
cut = {k: cut_tree(Z, k) for k in (2, 3, 4, 5)}
R["ward"] = {"alturas_ultimas": Z[-6:, 2].round(3).tolist(), "tamanos_ultimas": Z[-6:, 3].astype(int).tolist(),
             "ari_vs_orbit": {k: float(ARI(y, cut[k])) for k in cut},
             "ari_vs_kmeans": {k: float(ARI(d[f'km{k}'], cut[k])) for k in (2, 3, 4)},
             "tamanos": {k: np.bincount(cut[k]).tolist() for k in cut}}
# bifurcación principal
l2 = cut[2]; diff = X[l2 == 0].mean(0) - X[l2 == 1].mean(0)
grandes = l2 == (0 if d.eName[l2 == 0].isin(["Jupiter"]).any() else 1)
R["bifurcacion1"] = dict(altura=float(Z[-1, 2]), n_grandes=int(grandes.sum()), n_pequenos=int((~grandes).sum()),
                         dif_centroides_z=np.round(X[grandes].mean(0) - X[~grandes].mean(0), 3).tolist(),
                         contrib_pct=np.round(100 * (X[grandes].mean(0) - X[~grandes].mean(0)) ** 2 /
                                              ((X[grandes].mean(0) - X[~grandes].mean(0)) ** 2).sum(), 1).tolist(),
                         medianas_grandes=d.loc[grandes, ["semimajorAxis", "eccentricity", "meanRadius", "mass_kg"]].median().to_dict(),
                         medianas_pequenos=d.loc[~grandes, ["semimajorAxis", "eccentricity", "meanRadius", "mass_kg"]].median().to_dict())
# segunda bifurcación: planetas vs satélites regulares grandes (dentro del grupo "grandes")
l3 = cut[3]
pl = l3 == l3[d.index[d.eName == "Jupiter"][0]]
sat_reg = (l3 != l3[d.index[d.eName == "Jupiter"][0]]) & grandes
dd = X[pl].mean(0) - X[sat_reg].mean(0)
R["bifurcacion2"] = dict(altura=float(Z[-2, 2]), n_planetas=int(pl.sum()), n_satelites_regulares=int(sat_reg.sum()),
                         dif_centroides_z=dd.round(3).tolist(), contrib_pct=(100 * dd ** 2 / (dd ** 2).sum()).round(1).tolist(),
                         miembros_planetas=d.eName[pl].tolist())
Dc = squareform(cophenet(Z)); idx = {nm: i for i, nm in enumerate(d.eName)}
pairs = [("Jupiter", "Saturn"), ("Jupiter", "Uranus"), ("Earth", "Mars"), ("Jupiter", "Earth"), ("Jupiter", "Ganymede"),
         ("Earth", "Titan"), ("Mercury", "Ganymede"), ("Jupiter", "Elara"), ("Earth", "Puck"), ("Ganymede", "Elara"),
         ("Titan", "Himalia"), ("Jupiter", "Metis")]
R["cofenetica"] = {f"{a}-{b}": round(float(Dc[idx[a], idx[b]]), 3) for a, b in pairs}
R["corr_cofenetica"] = float(cophenet(Zs, __import__("scipy.spatial.distance", fromlist=["pdist"]).pdist(X))[0])
R["nombres_grupo_cut3"] = {int(c): d.eName[l3 == c].tolist() for c in range(3)}

NOM_W = {}
_leaves = {i: [i] for i in range(n)}
for _i, (_a, _b, _h, _s) in enumerate(Z):
    _leaves[n + _i] = _leaves[int(_a)] + _leaves[int(_b)]
_col_w = {}
for c in range(3):
    dom = int(np.bincount(d.km3.values[l3 == c]).argmax())
    _col_w[c] = CL[dom]; NOM_W[c] = NOM3[dom]


def _color_rama(k):
    ls = set(l3[_leaves[k]])
    return _col_w[ls.pop()] if len(ls) == 1 else "#8a8a8a"


R["ward_grupos_k3"] = {NOM_W[c]: int((l3 == c).sum()) for c in range(3)}
hcorte = (Z[-3, 2] + Z[-2, 2]) / 2          # un corte entre la 3.ª y la 2.ª fusión final deja 3 ramas

# Figura 4: dendrograma completo (sin nombres; los nombres van en fig04_dendrograma_hojas)
fig, a = plt.subplots(figsize=(12.5, 5.2))
dendrogram(Z, no_labels=True, ax=a, link_color_func=_color_rama, above_threshold_color="#8a8a8a")
a.axhline(hcorte, color=INK, ls="--", lw=1)
a.text(a.get_xlim()[1], hcorte + .3, "corte con k = 3", ha="right", va="bottom", fontsize=9.5)
a.set_ylabel("Altura de fusión (Ward)"); a.set_xlabel(f"{n} cuerpos (cada hoja es un cuerpo)"); a.grid(axis="x", visible=False)
a.set_title("Dendrograma de Ward")
a.annotate(f"{Z[-1,2]:.1f}", (a.get_xlim()[1] * .5, Z[-1, 2]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
a.annotate(f"{Z[-2,2]:.1f}", (a.get_xlim()[1] * .78, Z[-2, 2]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
a.legend(handles=[Patch(color=_col_w[c], label=f"{NOM_W[c]} (n = {(l3 == c).sum()})") for c in np.argsort(-np.bincount(l3))], loc="upper right", fontsize=9.5)
fig.tight_layout(); guardar(fig, "fig04_dendrograma")

# Figura 4b: dendrograma truncado en 12 ramas, con el número de cuerpos de cada una
fig, a = plt.subplots(figsize=(9.5, 5.0))
dendrogram(Z, truncate_mode="lastp", p=12, show_leaf_counts=True, ax=a, link_color_func=_color_rama,
           above_threshold_color="#8a8a8a", leaf_font_size=10)
a.axhline(hcorte, color=INK, ls="--", lw=1)
a.set_ylabel("Altura de fusión (Ward)"); a.set_xlabel("(n) = número de cuerpos reunidos en la rama"); a.grid(axis="x", visible=False)
xr = a.get_xlim()[1]
a.annotate(f"{Z[-1,2]:.1f}", (xr * .5, Z[-1, 2]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
a.annotate(f"{Z[-2,2]:.1f}", (xr * .72, Z[-2, 2]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
a.set_title("Dendrograma truncado a 12 ramas")
a.legend(handles=[Patch(color=_col_w[c], label=f"{NOM_W[c]} (n = {(l3 == c).sum()})") for c in np.argsort(-np.bincount(l3))], loc="upper right", fontsize=9)
fig.tight_layout(); guardar(fig, "fig04b_dendrograma_resumen")

# Figura 4c: dendrograma con el nombre de cada cuerpo (alto: una fila por cuerpo)
fig, a = plt.subplots(figsize=(8.5, 0.2 * n + 1.5))
dendrogram(Z, labels=d.eName.tolist(), orientation="left", leaf_font_size=8, ax=a, link_color_func=_color_rama,
           above_threshold_color="#8a8a8a")
a.axvline(hcorte, color=INK, ls="--", lw=.9); a.grid(False)
a.set_xlabel("Altura de fusión (Ward)"); a.set_title(f"Dendrograma de Ward con los {n} cuerpos")
fig.savefig(f"{OUT}/fig04c_dendrograma_hojas.png", dpi=110); plt.close(fig)
ypm = np.where(y == 1, 1, -1)
GRID = [(C, g) for C in (0.1, 1, 10, 100) for g in (0.05, 0.25, 1, 4)]
bacc = lambda yt, yp: np.mean([(yp[yt == c] == c).mean() for c in np.unique(yt)])


def nested_cv(Xs, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    pl_, ps_, ch = np.zeros(len(y), int), np.zeros(len(y), int), []
    for tr, te in skf.split(Xs, y):
        pl_[te] = LDA().fit(Xs[tr], y[tr]).predict(Xs[te])
        best = None
        for C, g in GRID:
            sc = []
            for a_, b_ in StratifiedKFold(3, shuffle=True, random_state=seed + 1).split(Xs[tr], y[tr]):
                m = SVM_RBF(C=C, gamma=g).fit(Xs[tr][a_], ypm[tr][a_])
                sc.append(bacc(ypm[tr][b_], m.predict(Xs[tr][b_])))
            if best is None or np.mean(sc) > best[0] + 1e-9:
                best = (np.mean(sc), C, g)
        ch.append(best[1:])
        m = SVM_RBF(C=best[1], gamma=best[2]).fit(Xs[tr], ypm[tr]); ps_[te] = (m.predict(Xs[te]) == 1).astype(int)
    return pl_, ps_, ch


def best_hyper(Xs, seed=0):
    best = None
    for C, g in GRID:
        sc = []
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs, y):
            m = SVM_RBF(C=C, gamma=g).fit(Xs[a_], ypm[a_]); sc.append(bacc(ypm[b_], m.predict(Xs[b_])))
        if best is None or np.mean(sc) > best[0] + 1e-9:
            best = (np.mean(sc), C, g)
    return best[1], best[2]


sets = {"4 variables (a, e, R, M)": [0, 1, 2, 3], "solo físicas (R, M)": [2, 3], "solo órbita (a)": [0]}
R["clasificacion"] = {}
cms = {}
for nm, cols in sets.items():
    Xs = X[:, cols]
    pl_, ps_, ch = nested_cv(Xs, 0)
    Ch, gh = best_hyper(Xs)
    lda_full = LDA().fit(Xs, y); svm_full = SVM_RBF(C=Ch, gamma=gh).fit(Xs, ypm)
    ip_l = lda_full.predict(Xs); ip_s = (svm_full.predict(Xs) == 1).astype(int)
    # repetición con 5 semillas (robustez)
    rob = []
    for s in range(1, 5):
        a1, b1, _ = nested_cv(Xs, s); rob.append((int((a1 != y).sum()), int((b1 != y).sum())))
    R["clasificacion"][nm] = dict(
        cv_lda=confusion(y, pl_).tolist(), cv_svm=confusion(y, ps_).tolist(),
        insample_lda=confusion(y, ip_l).tolist(), insample_svm=confusion(y, ip_s).tolist(),
        err_lda=d.eName[pl_ != y].tolist(), err_svm=d.eName[ps_ != y].tolist(),
        hiper_finales=[Ch, gh], hiper_por_pliegue=[list(map(float, c)) for c in ch],
        n_sv=int(svm_full.n_support_), robustez_semillas_err_lda_svm=rob,
        w_lda=lda_full.W_.ravel().round(3).tolist(), autovalor=float(lda_full.eigvals_[0]))
    cms[nm] = (confusion(y, pl_), confusion(y, ps_))
# validación de implementaciones propias vs sklearn (modelo con 4 variables)
l = LDA().fit(X, y); sl = SKLDA().fit(X, y)
Ch, gh = R["clasificacion"]["4 variables (a, e, R, M)"]["hiper_finales"]
sv = SVM_RBF(C=Ch, gamma=gh).fit(X, ypm); ssv = SVC(C=Ch, gamma=gh).fit(X, ypm)
Xg = np.random.default_rng(0).normal(size=(500, 4)) * 1.5
R["validacion_clasificadores"] = dict(lda_acuerdo_pred=float((l.predict(Xg) == sl.predict(Xg)).mean()),
                                      svm_acuerdo_pred=float((sv.predict(Xg) == ssv.predict(Xg)).mean()),
                                      svm_sv_propio=int(sv.n_support_), svm_sv_sklearn=int(ssv.n_support_.sum()))

# Figura 6: matrices de confusión (validación cruzada anidada), una columna por conjunto de variables
nombres_set = ["4 variables (a, e, R, M)", "solo físicas (R, M)", "solo órbita (a)"]
titulos_set = ["Con las 4 variables", "Solo radio y masa", "Solo semieje mayor"]
fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.6))
for c_, nm in enumerate(nombres_set):
    for r_, (mdl, M_) in enumerate(zip(["LDA", "SVM RBF"], cms[nm])):
        a = ax[r_, c_]; a.grid(False)
        a.imshow(M_, cmap="Blues", vmin=0, vmax=M_.max() * 1.15)
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(M_[i, j]), ha="center", va="center", fontsize=17, fontweight="bold",
                       color="white" if M_[i, j] > M_.max() * .5 else INK)
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_xticklabels(["predicho 0", "predicho 1"]); a.set_yticklabels(["real 0", "real 1"])
        err = int(M_.sum() - np.trace(M_))
        a.set_title(f"{mdl}: {err} error" + ("es" if err != 1 else ""), fontsize=11)
        for sp in a.spines.values(): sp.set_visible(False)
        a.tick_params(length=0)
    ax[0, c_].text(0.5, 1.28, titulos_set[c_], transform=ax[0, c_].transAxes, ha="center", fontsize=12.5, fontweight="bold")
fig.suptitle(f"Validación cruzada anidada de 5 pliegues ({len(d)} cuerpos)", x=0.01, ha="left", y=1.02, fontsize=11.5, color=MUTED)
fig.tight_layout(); guardar(fig, "fig06_confusion")

# Figura 5: proyección LDA (4 variables)
p = l.transform(X).ravel()
fig, a = plt.subplots(figsize=(8.2, 3.7))
bins = np.linspace(p.min(), p.max(), 45)
a.hist(p[y == 1], bins=bins, color=BLUE, edgecolor="white", linewidth=.5, label="orbit_type 1 (orbita un planeta)")
a.hist(p[y == 0], bins=bins, color=ORANGE, edgecolor="white", linewidth=.5, label="orbit_type 0 (orbita el Sol)")
a.set_xlabel("Posición sobre el eje discriminante de Fisher"); a.set_ylabel("Número de cuerpos"); a.legend(fontsize=9.5)
a.set_title("LDA: las dos clases proyectadas sobre su único eje")
fig.tight_layout(); guardar(fig, "fig05_lda_proyeccion")

# Figura 7: fronteras de decisión en el plano (R, M)
Xp = X[:, [2, 3]]; Cp, gp = R["clasificacion"]["solo físicas (R, M)"]["hiper_finales"]
l2d = LDA().fit(Xp, y); s2d = SVM_RBF(C=Cp, gamma=gp).fit(Xp, ypm)
gx, gy = np.meshgrid(np.linspace(Xp[:, 0].min() - .4, Xp[:, 0].max() + .4, 400), np.linspace(Xp[:, 1].min() - .4, Xp[:, 1].max() + .4, 400))
G = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
for a, mdl, nm in [(ax[0], l2d, "LDA: frontera lineal"), (ax[1], s2d, f"SVM RBF: frontera curva (C = {Cp:g}, γ = {gp:g})")]:
    pr = (mdl.predict(G).reshape(gx.shape) == 1).astype(int)
    a.contourf(gx, gy, pr, levels=[-.5, .5, 1.5], colors=[LIGHT_O, LIGHT_B], alpha=1)
    a.contour(gx, gy, pr, levels=[.5], colors=[INK], linewidths=1.5)
    a.scatter(Xp[y == 1, 0], Xp[y == 1, 1], s=26, color=BLUE, edgecolor="white", lw=.5, label="orbit_type 1", zorder=4)
    a.scatter(Xp[y == 0, 0], Xp[y == 0, 1], s=40, color=ORANGE, edgecolor="white", lw=.6, label="orbit_type 0", zorder=5)
    for nme, off in [("Ganymede", (10, -14)), ("Mercury", (-60, 2)), ("Mars", (8, 5)), ("Pluto", (10, -14)), ("1 Ceres", (-40, -14)),
                     ("Jupiter", (-18, 9)), ("Earth", (9, -3))]:
        if (d.eName == nme).any():
            i = d.index[d.eName == nme][0]; etiqueta(a, nme, Xp[i], off, nme.replace("1 ", ""), 8.5)
    a.set_xlabel("radio: z de log10(R)"); a.set_title(nm, fontsize=11.5); a.grid(False)
ax[0].set_ylabel("masa: z de log10(M)"); ax[0].legend(fontsize=9.5, loc="upper left")
fig.tight_layout(); guardar(fig, "fig07_fronteras")

# Figura 10: el semieje mayor por clase (por qué a casi separa las dos clases)
fig, a = plt.subplots(figsize=(10.5, 3.2))
rng = np.random.default_rng(1)
for cl_, col_, nm_, yy in [(1, BLUE, "orbit_type 1: orbita un planeta", 1), (0, ORANGE, "orbit_type 0: orbita el Sol", 0)]:
    xs = np.log10(d.semimajorAxis[y == cl_]); a.scatter(xs, yy + rng.uniform(-.22, .22, len(xs)), s=30, color=col_, edgecolor="white", lw=.5, alpha=.9, label=nm_, zorder=3)
um = R["umbral_a"]; ux = np.log10((um["max_satelite"] * um["min_heliocentrico"]) ** .5)
a.vlines(ux, -.6, 1.42, color=INK, ls="--", lw=1.1)
a.text(ux, 1.5, f"el satélite más lejano ({um['nombre_max_satelite']}, {um['max_satelite']:.2e} km)\nqueda antes del cuerpo heliocéntrico más cercano ({um['nombre_min_heliocentrico'].replace('1 ','')}, {um['min_heliocentrico']:.2e} km)",
       ha="center", va="bottom", fontsize=9, color=INK)
a.set_yticks([0, 1]); a.set_yticklabels(["orbita el Sol\n(0)", "orbita un planeta\n(1)"]); a.set_ylim(-.6, 2.15); a.grid(axis="y", visible=False)
a.set_xlabel("log10 del semieje mayor a (km)"); a.set_title("Un solo número casi separa las dos clases: el semieje mayor")
fig.tight_layout(); guardar(fig, "fig10_semieje_por_clase")

# pares cercanos entre clases en (R, M)
pairs = []
for i in np.where(y == 0)[0]:
    dist = np.linalg.norm(Xp[y == 1] - Xp[i], axis=1); j = np.where(y == 1)[0][dist.argmin()]
    pairs.append(dict(cuerpo0=d.eName[i], R0=d.meanRadius[i], M0=d.mass_kg[i], cercano1=d.eName[j], R1=d.meanRadius[j], M1=d.mass_kg[j], dist_z=float(dist.min())))
R["pares_cercanos_RM"] = sorted(pairs, key=lambda q: q["dist_z"])

raw_all = raw.copy()
raw_all["eccentricity"] = raw_all.eccentricity                    # sin corregir e>=1
sc_ref = d.km3.values; names_ref = set(d.eName)


def run_scenario(df, log, z, k=3):
    Xs, _ = build_features(df, log=log, zscore=z)
    lab, C, J_ = kmeans(Xs, k, seed=SEED)
    var = Xs.var(0); share = var / var.sum()
    # centroides en unidades originales
    cen = np.array([df[FEATURES].to_numpy(float)[lab == c].mean(0) for c in range(k)])
    in_ref = df.eName.isin(names_ref).values
    ref = d.set_index("eName").km3.reindex(df.eName[in_ref]).values
    return dict(n=int(len(df)), tamanos=np.bincount(lab, minlength=k).tolist(), ari_orbit=float(ARI(df.orbit_type, lab)),
                ari_vs_referencia=float(ARI(ref, lab[in_ref])), share_var=share.round(4).tolist(),
                centroides_orig=cen.tolist(), lab=lab)


d_clean_raw = d[["eName"] + FEATURES + ["orbit_type"]]
corr_all = raw_all[raw_all.semimajorAxis > 0].reset_index(drop=True)       # a>0 solo para poder usar log10
sc = {
    "Referencia: limpio + log10 + z": run_scenario(d, True, True),
    "A: limpio, SIN log ni z (unidades físicas)": run_scenario(d, False, False),
    "B: limpio, z-score SIN log10": run_scenario(d, False, True),
    "C: log10 + z, CON valores corruptos": run_scenario(corr_all, True, True),
    "D: datos crudos (corruptos), sin log ni z": run_scenario(raw_all, False, False),
}
for kx, v in sc.items():
    v.pop("lab")
R["pregunta1"] = sc
# detalle del escenario C: dónde cae la fila "centinela"
labC = kmeans(build_features(corr_all, True, True)[0], 3, seed=SEED)[0]
sent = (corr_all.meanRadius == R_SENTINEL).values
R["pregunta1_C_centinelas"] = dict(n_centinela_R33=int(sent.sum()), reparto_en_clusters=np.bincount(labC[sent], minlength=3).tolist(),
                                   z_e_max=float(build_features(corr_all, True, True)[0][:, 1].max()),
                                   z_e_mediana=float(np.median(build_features(corr_all, True, True)[0][:, 1])))
ecor = build_features(corr_all, True, True)[0][:, 1]
R["pregunta1_C_e"] = dict(e_ge1=int((corr_all.eccentricity >= 1).sum()), e_lt1=int((corr_all.eccentricity < 1).sum()),
                          z_menor=float(ecor.min()), z_mayor=float(ecor.max()))
raw_ranges = {c: [float(d[c].min()), float(d[c].max())] for c in FEATURES}
R["rangos_originales"] = raw_ranges
# Figura 8: Pregunta 1
nom_esc = ["Referencia\n(limpio, log10 + z)", "A: sin log ni z", "B: z sin log10", "C: log10 + z con\nvalores corruptos", "D: datos crudos"]
col_esc = ["#8a8a8a", BLUE, ORANGE, AQUA, VIOLET]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
w = .15
for i, (nm, v) in enumerate(sc.items()):
    ax[0].bar(np.arange(4) + (i - 2) * w, np.array(v["share_var"]) * 100, w * .9, label=nom_esc[i].replace("\n", " "), color=col_esc[i], edgecolor="white", linewidth=.6)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["a", "e", "R", "M"], fontsize=11); ax[0].set_ylabel("% de la varianza total de la matriz")
ax[0].set_title("Qué variable decide la distancia"); ax[0].legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.45, 1.0))
ari_vals = [v["ari_orbit"] for v in sc.values()]
ax[1].barh(range(5), ari_vals, color=col_esc, edgecolor="white", height=.68)
ax[1].set_yticks(range(5)); ax[1].set_yticklabels(nom_esc, fontsize=9); ax[1].invert_yaxis(); ax[1].grid(axis="y", visible=False)
for i, vv in enumerate(ari_vals):
    ax[1].text(vv + .008, i, f"{vv:.3f}   ({list(sc.values())[i]['n']} cuerpos; clusters {'/'.join(str(t) for t in sorted(list(sc.values())[i]['tamanos'], reverse=True))})",
               va="center", fontsize=8.6)
ax[1].set_xlim(0, max(ari_vals) * 3.1); ax[1].set_xlabel("ARI frente a orbit_type (k = 3)"); ax[1].set_title("Efecto sobre el agrupamiento")
fig.tight_layout(); guardar(fig, "fig08_pregunta1")

# =============================== TABLAS ======================================
d.to_csv(f"{OUT}/sol_objects_limpio_con_clusters.csv", index=False, encoding="utf-8-sig")
with open(f"{OUT}/results.json", "w", encoding="utf-8") as _f:
    json.dump(R, _f, indent=1, ensure_ascii=False, default=float)
print("OK", len(d))
