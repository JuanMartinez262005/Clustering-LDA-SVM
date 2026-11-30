# -*- coding: utf-8 -*-
"""Ejecuta la Tarea 8 completa.

Uso (desde la raíz del repo):  python src/tarea8_main.py [data/sol_objects.ods] [resultados]
Sin argumentos usa data/sol_objects.ods y escribe en resultados/ (tarda unos 3 minutos).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, cophenet, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SKLDA
from sklearn.svm import SVC
from tarea8_lib import *

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_RAIZ, "data", "sol_objects.ods")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_RAIZ, "resultados")
if not os.path.exists(PATH):
    sys.exit(f"No encuentro el archivo de datos: {PATH}")
os.makedirs(OUT, exist_ok=True)
SEED = 42
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
CL = [BLUE, ORANGE, AQUA, "#6a4ce2"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "figure.dpi": 130, "savefig.bbox": "tight"})
R = {}                                         # resultados -> results.json
NAMES = ["log10(a) [km]", "e", "log10(R) [km]", "log10(M) [kg]"]

# =============================== PASO 1 ======================================
d, rep, raw = load_and_clean(PATH)
X, stats = build_features(d)
y = d.orbit_type.values
R["limpieza"] = rep
R["stats"] = {"media": stats[0].tolist(), "desv": stats[1].tolist()}
fig, ax = plt.subplots(2, 4, figsize=(12, 5.2))
titles = ["semimajorAxis (km)", "eccentricity", "meanRadius (km)", "mass_kg"]
for j in range(4):
    v = d[FEATURES[j]].to_numpy()
    ax[0, j].hist(v, bins=30, color=BLUE); ax[0, j].set_title(titles[j], fontsize=10)
    ax[1, j].hist(X[:, j], bins=30, color=ORANGE)
    ax[1, j].set_xlabel("z" + (" (tras log10)" if j != 1 else ""))
ax[0, 0].set_ylabel("Original (limpio)"); ax[1, 0].set_ylabel("log10 + Z-score")
fig.suptitle("Paso 1 · efecto del log10 y la estandarización (162 cuerpos)", y=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig01_escalado.png"); plt.close(fig)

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
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ks, J, "-o", color=BLUE, ms=6); ax[0].plot(K_OPT, J[K_OPT - 1], "o", ms=12, mfc="none", mec=ORANGE, mew=2)
ax[0].annotate(f"codo k={K_OPT}", (K_OPT, J[K_OPT - 1]), xytext=(K_OPT + 0.8, J[K_OPT - 1] + 120), color=INK)
ax[0].set_xlabel("k"); ax[0].set_ylabel("Inercia WCSS"); ax[0].set_title("Método del codo")
ax[1].plot(ks[1:], sil[1:], "-o", color=AQUA, ms=6); ax[1].set_xlabel("k"); ax[1].set_ylabel("Silhouette")
ax[1].set_title("Coeficiente de silueta"); ax[1].set_xticks(ks)
fig.tight_layout(); fig.savefig(f"{OUT}/fig02_codo.png"); plt.close(fig)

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

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
lab3 = d.km3.values
for c in range(3):
    m = lab3 == c
    ax[0].scatter(X[m, 0], X[m, 3], s=22, color=CL[c], alpha=.85, edgecolor="white", lw=.4, label=f"cluster {c} (n={m.sum()})")
C3 = np.array(km[3]["centroides_z"]); ax[0].scatter(C3[:, 0], C3[:, 3], marker="X", s=140, c="black", label="centroides", zorder=5)
for n, off in [("Jupiter", (-8, 8)), ("Earth", (4, 6)), ("Ganymede", (-20, 10)), ("Pluto", (-14, 8)), ("Himalia", (6, 6))]:
    i = d.index[d.eName == n][0]; ax[0].annotate(n, (X[i, 0], X[i, 3]), fontsize=8, xytext=off, textcoords="offset points")
ax[0].set_xlabel("z[log10 a]"); ax[0].set_ylabel("z[log10 M]"); ax[0].legend(fontsize=8, loc="lower right")
ax[0].set_title(f"K-Means k=3 en (a, M)")
for c in range(3):
    m = lab3 == c
    ax[1].scatter(X[m, 1], X[m, 2], s=22, color=CL[c], alpha=.85, edgecolor="white", lw=.4)
ax[1].scatter(C3[:, 1], C3[:, 2], marker="X", s=140, c="black", zorder=5)
ax[1].set_xlabel("z[e]"); ax[1].set_ylabel("z[log10 R]"); ax[1].set_title("K-Means k=3 en (e, R)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig03_kmeans.png"); plt.close(fig)

# =============================== PASO 3 ======================================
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

hmain = Z[-3, 2] * 0.0 + 14.0
H = 0.215 * n + 1.5
fig, a = plt.subplots(figsize=(8, H))
dn = dendrogram(Z, labels=d.eName.tolist(), orientation="left", leaf_font_size=7.2, color_threshold=hmain,
                above_threshold_color=GREY, ax=a, link_color_func=None)
a.axvline(hmain, color=INK, ls="--", lw=.8); a.text(hmain + .2, 1, "corte k=3", fontsize=8, va="bottom")
a.set_xlabel("Distancia de enlace (Ward, Euclídea sobre z-scores)"); a.grid(False)
a.set_title("Dendrograma Ward · 162 cuerpos")
fig.savefig(f"{OUT}/fig04_dendrograma_completo.png"); plt.close(fig)
fig, a = plt.subplots(figsize=(8, 4))
dendrogram(Z, truncate_mode="lastp", p=12, show_leaf_counts=True, ax=a, color_threshold=hmain, above_threshold_color=GREY)
a.axhline(hmain, color=INK, ls="--", lw=.8); a.set_ylabel("Distancia de enlace (Ward)"); a.grid(False)
a.set_xlabel("(n) = número de cuerpos en la rama"); a.set_title("Dendrograma truncado (12 ramas)")
for h, t in [(Z[-1, 2], f"{Z[-1,2]:.2f}"), (Z[-2, 2], f"{Z[-2,2]:.2f}")]:
    a.text(a.get_xlim()[1] * .98, h, t, ha="right", va="bottom", fontsize=8)
fig.savefig(f"{OUT}/fig04b_dendrograma_resumen.png"); plt.close(fig)

# =============================== PASO 4 ======================================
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

fig, ax = plt.subplots(2, 2, figsize=(8.4, 7))
for r_, nm in enumerate(["4 variables (a, e, R, M)", "solo físicas (R, M)"]):
    for c_, (mdl, M_) in enumerate(zip(["LDA", "SVM RBF"], cms[nm])):
        a = ax[r_, c_]; a.grid(False)
        a.imshow(M_, cmap="Blues", vmin=0, vmax=M_.max())
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(M_[i, j]), ha="center", va="center", fontsize=15,
                       color="white" if M_[i, j] > M_.max() * .55 else INK)
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_xticklabels(["pred 0", "pred 1"]); a.set_yticklabels(["real 0", "real 1"])
        a.set_title(f"{mdl} · {nm}", fontsize=9)
fig.suptitle("Matrices de confusión (validación cruzada anidada 5×, 162 cuerpos)", y=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig06_confusion.png"); plt.close(fig)

# proyección LDA (4 variables)
p = l.transform(X).ravel()
fig, a = plt.subplots(figsize=(7.5, 3.4))
bins = np.linspace(p.min(), p.max(), 40)
a.hist(p[y == 1], bins=bins, color=BLUE, alpha=.9, label="orbit_type 1 (satélites)")
a.hist(p[y == 0], bins=bins, color=ORANGE, alpha=.9, label="orbit_type 0 (heliocéntricos)")
a.set_xlabel("Proyección discriminante  y = (x − μ)·w   (único eje: C−1 = 1)"); a.set_ylabel("N.º de cuerpos"); a.legend(fontsize=8)
a.set_title("LDA: proyección sobre el eje de Fisher"); fig.savefig(f"{OUT}/fig05_lda_proyeccion.png"); plt.close(fig)

# fronteras en el plano físico (R, M)
Xp = X[:, [2, 3]]; Cp, gp = R["clasificacion"]["solo físicas (R, M)"]["hiper_finales"]
l2d = LDA().fit(Xp, y); s2d = SVM_RBF(C=Cp, gamma=gp).fit(Xp, ypm)
gx, gy = np.meshgrid(np.linspace(Xp[:, 0].min() - .4, Xp[:, 0].max() + .4, 300), np.linspace(Xp[:, 1].min() - .4, Xp[:, 1].max() + .4, 300))
G = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
for a, mdl, nm in [(ax[0], l2d, "LDA (frontera lineal)"), (ax[1], s2d, f"SVM RBF (C={Cp:g}, γ={gp:g})")]:
    pr = mdl.predict(G).reshape(gx.shape)
    pr = (pr == 1).astype(int)
    a.contourf(gx, gy, pr, levels=[-.5, .5, 1.5], colors=["#fde3d3", "#dcebfb"], alpha=.9)
    a.contour(gx, gy, pr, levels=[.5], colors=[INK], linewidths=1.3)
    a.scatter(Xp[y == 1, 0], Xp[y == 1, 1], s=18, color=BLUE, edgecolor="white", lw=.3, label="orbit_type 1")
    a.scatter(Xp[y == 0, 0], Xp[y == 0, 1], s=34, color=ORANGE, edgecolor="white", lw=.4, label="orbit_type 0")
    for nme, off in [("Ganymede", (14, -16)), ("Mercury", (-46, 8)), ("Mars", (6, 6)), ("Pluto", (8, -14)),
                     ("1 Ceres", (-14, -14)), ("Triton", (-34, 10)), ("Jupiter", (-18, 8)), ("Earth", (6, -2))]:
        i = d.index[d.eName == nme][0]; a.annotate(nme.replace("1 ", ""), Xp[i], fontsize=7.5, xytext=off, textcoords="offset points")
    a.set_xlabel("z[log10 R]"); a.set_title(nm, fontsize=10); a.grid(False)
ax[0].set_ylabel("z[log10 M]"); ax[0].legend(fontsize=8, loc="upper left")
fig.suptitle("Fronteras de decisión en el plano físico (R, M) · entrenadas con los 162 cuerpos", y=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig07_fronteras.png"); plt.close(fig)

# pares cercanos entre clases en (R, M) (evidencia de masas/radios comparables)
pairs = []
for i in np.where(y == 0)[0]:
    dist = np.linalg.norm(Xp[y == 1] - Xp[i], axis=1); j = np.where(y == 1)[0][dist.argmin()]
    pairs.append(dict(cuerpo0=d.eName[i], R0=d.meanRadius[i], M0=d.mass_kg[i], cercano1=d.eName[j], R1=d.meanRadius[j], M1=d.mass_kg[j], dist_z=float(dist.min())))
R["pares_cercanos_RM"] = sorted(pairs, key=lambda q: q["dist_z"])

# =============================== PREGUNTA 1 ==================================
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
# figura Q1
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
labs = ["a", "e", "R", "M"]; w = .16
for i, (nm, v) in enumerate(sc.items()):
    ax[0].bar(np.arange(4) + (i - 2) * w, np.array(v["share_var"]) * 100, w * .92, label=["Ref.: log10+z (limpio)", "A: sin log ni z", "B: z sin log10", "C: log10+z con corruptos", "D: crudo"][i], color=[GREY, BLUE, ORANGE, AQUA, "#6a4ce2"][i])
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labs); ax[0].set_ylabel("% de la varianza total de la matriz")
ax[0].set_title("¿Qué variable manda en la distancia euclídea?"); ax[0].legend(fontsize=7.5, ncol=1)
ari_vals = [v["ari_orbit"] for v in sc.values()]
ax[1].barh(range(5), ari_vals, color=[GREY, BLUE, ORANGE, AQUA, "#6a4ce2"]); ax[1].set_yticks(range(5)); ax[1].set_yticklabels(["Ref.", "A", "B", "C", "D"]); ax[1].invert_yaxis()
for i, vv in enumerate(ari_vals): ax[1].text(max(vv, 0) + .01, i, f"{vv:.3f}", va="center", fontsize=8)
ax[1].set_xlabel("ARI vs orbit_type (k=3)"); ax[1].set_title("Impacto sobre el agrupamiento")
fig.tight_layout(); fig.savefig(f"{OUT}/fig08_pregunta1.png"); plt.close(fig)

# =============================== TABLAS CSV ==================================
d.to_csv(f"{OUT}/sol_objects_limpio_con_clusters.csv", index=False, encoding="utf-8-sig")
with open(f"{OUT}/results.json", "w", encoding="utf-8") as _f:
    json.dump(R, _f, indent=1, ensure_ascii=False, default=float)
print("OK", len(d))
