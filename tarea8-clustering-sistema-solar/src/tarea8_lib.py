# -*- coding: utf-8 -*-
"""
Tarea 8 - Introducción a Métodos de Machine Learning
Algoritmos implementados desde cero con NumPy:
  - carga y limpieza de la tabla sol_objects
  - K-Means (k-means++, múltiples reinicios)
  - Clustering jerárquico aglomerativo (Ward, Lance-Williams)
  - LDA (criterio de Fisher + regla de Bayes con covarianza compartida)
  - SVM (soft-margin, kernel RBF, optimizador SMO)
scikit-learn / scipy se usan SOLO para validar las implementaciones propias
y para métricas (ARI, silhouette) y el dibujo del dendrograma.
"""
import numpy as np
import pandas as pd

R_SENTINEL = 33.0          # valor repetido en meanRadius (dato corrupto)
M_SENTINEL = 2.4e16        # masa de relleno repetida en el archivo original
FEATURES = ["semimajorAxis", "eccentricity", "meanRadius", "mass_kg"]



# ----------------------------------------------------------------------------
# PASO 1. Carga, limpieza, log10 y Z-score
# ----------------------------------------------------------------------------
def _to_float(v):
    """Convierte a float tolerando comas decimales ('1821,5', '3,84E+05')."""
    if isinstance(v, str):
        v = v.strip().replace(" ", "").replace(",", ".")
    return float(v)


def load_raw(path):
    df = pd.read_excel(path, engine="odf", dtype=object)
    for c in FEATURES:
        df[c] = df[c].map(_to_float)          # comas -> puntos, tipo float
    df["orbit_type"] = df["orbit_type"].astype(int)
    df["eName"] = df["eName"].astype(str)
    return df


def fix_eccentricity(e):
    """Error de millares: toda órbita ligada cumple 0<=e<1, luego e>=1 -> e/1000."""
    e = np.asarray(e, float).copy()
    e[e >= 1] = e[e >= 1] / 1000.0
    return e


def load_and_clean(path, drop_mass_placeholder=True):
    """Devuelve (df_limpio, informe, raw). El informe cuenta cada anomalía.

    Es la limpieza mínima del archivo ORIGINAL (.ods). Solo se usa para describir
    sus anomalías y para los escenarios con datos sin limpiar de la Pregunta 1.
    """
    raw = load_raw(path)
    d = raw.copy()
    rep = {"n_raw": len(d)}
    rep["e_ge_1"] = int((d.eccentricity >= 1).sum())
    d["eccentricity"] = fix_eccentricity(d.eccentricity)
    bad_R = d.meanRadius == R_SENTINEL
    bad_M = d.mass_kg == M_SENTINEL
    bad_a = d.semimajorAxis <= 0
    rep.update(R33=int(bad_R.sum()), M_placeholder=int(bad_M.sum()),
               a_cero=int(bad_a.sum()),
               M_placeholder_con_R_valido=int((bad_M & ~bad_R).sum()))
    drop = bad_R | bad_a | (bad_M if drop_mass_placeholder else False)
    rep["descartadas"] = d.loc[drop, "eName"].tolist()
    d = d.loc[~drop].reset_index(drop=True)
    rep["n_clean"] = len(d)
    rep["por_clase"] = d.orbit_type.value_counts().sort_index().to_dict()
    return d, rep, raw


def load_corregido(path, keep_contradictory=False):
    """Carga el libro corregido (verificado contra JPL y Wikipedia) (hojas 'lunas' y 'no_lunas').

    Ya trae e, R y M verificados contra JPL/Wikipedia; lo que sigue marcado como
    relleno (R = 33 o M = 2.4e16), vacío o con a = 0 se descarta. Las 2 lunas con
    radio y masa 'contradictorios' (Rosalind, Perdita) se excluyen salvo que
    keep_contradictory=True. Devuelve (df_limpio, informe, tabla_unida).
    """
    L = pd.read_excel(path, sheet_name="lunas")
    N = pd.read_excel(path, sheet_name="no_lunas")
    cols = ["eName", "orbit_type"] + FEATURES
    raw = pd.concat([L[cols + ["calidad"]], N[cols]], ignore_index=True)
    for c in FEATURES:
        raw[c] = pd.to_numeric(raw[c].map(lambda v: np.nan if (isinstance(v, str) and not v.strip()) else v), errors="coerce")
    raw["orbit_type"] = raw.orbit_type.astype(int)
    d = raw.copy()
    rep = {"n_raw": len(d)}
    rel = (d.meanRadius == R_SENTINEL) | (d.mass_kg == M_SENTINEL)
    vacio = d[FEATURES].isna().any(axis=1)
    a0 = d.semimajorAxis <= 0
    contra = d.calidad.fillna("").str.startswith("RADIO/MASA CONTRADICTORIOS") if not keep_contradictory else pd.Series(False, index=d.index)
    rep.update(relleno=int(rel.sum()), vacio=int((vacio & ~rel).sum()), a_cero=int((a0 & ~rel & ~vacio).sum()),
               contradictorias=int((contra & ~rel & ~vacio & ~a0).sum()))
    drop = rel | vacio | a0 | contra
    rep["descartadas"] = d.loc[drop, "eName"].tolist()
    d = d.loc[~drop, cols].reset_index(drop=True)
    rep["n_clean"] = len(d)
    rep["por_clase"] = d.orbit_type.value_counts().sort_index().to_dict()
    return d, rep, raw


def build_features(d, log=True, zscore=True, stats=None):
    """Matriz X (N x 4): [a, e, R, M]; log10 en a, R, M; Z-score columna a columna."""
    X = d[FEATURES].to_numpy(float).copy()
    if log:
        for j in (0, 2, 3):
            X[:, j] = np.log10(X[:, j])
    if zscore:
        if stats is None:
            stats = (X.mean(0), X.std(0))
        X = (X - stats[0]) / stats[1]
    return X, stats


# ----------------------------------------------------------------------------
# PASO 2. K-Means
# ----------------------------------------------------------------------------
def _sqdist(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)


def _kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = _sqdist(X, np.array(C)).min(1)
        if d2.sum() == 0:
            C.append(X[rng.integers(len(X))]); continue
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C)


def kmeans(X, k, n_init=30, max_iter=300, tol=1e-10, seed=0):
    """Lloyd + k-means++. Devuelve (etiquetas, centroides, inercia WCSS)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        for _it in range(max_iter):
            lab = _sqdist(X, C).argmin(1)                       # asignación
            Cn = np.array([X[lab == j].mean(0) if (lab == j).any()
                           else X[rng.integers(len(X))] for j in range(k)])
            shift = np.abs(Cn - C).max()                        # actualización
            C = Cn
            if shift < tol:                                     # convergencia
                break
        lab = _sqdist(X, C).argmin(1)
        J = _sqdist(X, C)[np.arange(len(X)), lab].sum()
        if best is None or J < best[2]:
            best = (lab, C, J)
    return best


# ----------------------------------------------------------------------------
# PASO 3. Aglomerativo con Ward (Lance-Williams) -> matriz de enlaces Z
# ----------------------------------------------------------------------------
def ward_linkage(X):
    """Matriz Z (N-1 x 4) en formato scipy: [i, j, altura, tamaño]."""
    n = len(X)
    D2 = _sqdist(X, X)
    np.fill_diagonal(D2, np.inf)
    active = {i: 1 for i in range(n)}          # id de cluster -> tamaño
    ids = list(range(n))                       # fila de D2 -> id de cluster
    Z = np.zeros((n - 1, 4))
    D = D2.copy()
    for step in range(n - 1):
        sub = D[np.ix_([ids.index(c) for c in active], [ids.index(c) for c in active])]
        keys = list(active)
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        ca, cb = keys[a], keys[b]
        ia, ib = ids.index(ca), ids.index(cb)
        na, nb = active[ca], active[cb]
        dab = D[ia, ib]
        new = n + step
        Z[step] = [min(ca, cb), max(ca, cb), np.sqrt(dab), na + nb]
        # Lance-Williams para Ward sobre distancias cuadráticas
        D = np.pad(D, ((0, 1), (0, 1)), constant_values=np.inf)
        ids.append(new)
        inew = len(ids) - 1
        for ck, nk in active.items():
            if ck in (ca, cb):
                continue
            ik = ids.index(ck)
            dn = ((na + nk) * D[ia, ik] + (nb + nk) * D[ib, ik] - nk * dab) / (na + nb + nk)
            D[inew, ik] = D[ik, inew] = dn
        del active[ca], active[cb]
        active[new] = na + nb
        D[ia, :] = D[:, ia] = np.inf
        D[ib, :] = D[:, ib] = np.inf
    return Z


def cut_tree(Z, k):
    """Etiquetas al cortar el dendrograma en k clusters (deshace las k-1 últimas fusiones)."""
    n = len(Z) + 1
    lab = {i: i for i in range(n)}
    parent = list(range(2 * n - 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for s in range(n - k):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        parent[find(a)] = n + s; parent[find(b)] = n + s
    roots = [find(i) for i in range(n)]
    uniq = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([uniq[r] for r in roots])


# ----------------------------------------------------------------------------
# PASO 4a. LDA
# ----------------------------------------------------------------------------
class LDA:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        C, (N, d) = len(self.classes_), X.shape
        self.mu_ = X.mean(0)
        self.means_ = np.array([X[y == c].mean(0) for c in self.classes_])
        self.priors_ = np.array([(y == c).mean() for c in self.classes_])
        Sw = sum((X[y == c] - m).T @ (X[y == c] - m) for c, m in zip(self.classes_, self.means_))
        Sb = sum((y == c).sum() * np.outer(m - self.mu_, m - self.mu_)
                 for c, m in zip(self.classes_, self.means_))
        self.Sw_, self.Sb_ = Sw, Sb
        evals, evecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)       # Sw^-1 Sb w = λ w
        order = np.argsort(-evals.real)[: C - 1]
        self.W_ = evecs.real[:, order]                              # k <= C-1 ejes
        self.eigvals_ = evals.real[order]
        self.Sigma_ = Sw / (N - C)                                  # covarianza compartida
        P = np.linalg.pinv(self.Sigma_)
        self.coef_ = self.means_ @ P
        self.intercept_ = -0.5 * np.einsum("ij,ij->i", self.coef_, self.means_) + np.log(self.priors_)
        return self

    def transform(self, X):
        return (X - self.mu_) @ self.W_

    def decision_function(self, X):
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(1)]


# ----------------------------------------------------------------------------
# PASO 4b. SVM soft-margin con kernel RBF (SMO)
# ----------------------------------------------------------------------------
def rbf_kernel(A, B, gamma):
    return np.exp(-gamma * _sqdist(A, B))


class SVM_RBF:
    """Clasificador binario y in {-1,+1}. Dual: 0 <= alpha_i <= C, sum alpha_i y_i = 0."""

    def __init__(self, C=1.0, gamma=0.25, tol=1e-3, max_passes=10, max_iter=5000):
        self.C, self.gamma, self.tol = C, gamma, tol
        self.max_passes, self.max_iter = max_passes, max_iter

    def fit(self, X, y):
        n = len(y)
        K = rbf_kernel(X, X, self.gamma)
        a = np.zeros(n); b = 0.0; C = self.C
        passes = it = 0
        while passes < self.max_passes and it < self.max_iter:
            changed = 0
            for i in range(n):
                f = (a * y) @ K + b
                Ei = f[i] - y[i]
                if (y[i] * Ei < -self.tol and a[i] < C) or (y[i] * Ei > self.tol and a[i] > 0):
                    E = f - y
                    for j in np.argsort(-np.abs(E - Ei)):            # heurística |Ei-Ej| máx.
                        if j == i:
                            continue
                        Ej = E[j]
                        ai, aj = a[i], a[j]
                        if y[i] != y[j]:
                            L, H = max(0, aj - ai), min(C, C + aj - ai)
                        else:
                            L, H = max(0, ai + aj - C), min(C, ai + aj)
                        if L >= H:
                            continue
                        eta = 2 * K[i, j] - K[i, i] - K[j, j]
                        if eta >= 0:
                            continue
                        ajn = np.clip(aj - y[j] * (Ei - Ej) / eta, L, H)
                        if abs(ajn - aj) < 1e-6:
                            continue
                        ain = ai + y[i] * y[j] * (aj - ajn)
                        b1 = b - Ei - y[i] * (ain - ai) * K[i, i] - y[j] * (ajn - aj) * K[i, j]
                        b2 = b - Ej - y[i] * (ain - ai) * K[i, j] - y[j] * (ajn - aj) * K[j, j]
                        b = b1 if 0 < ain < C else (b2 if 0 < ajn < C else (b1 + b2) / 2)
                        a[i], a[j] = ain, ajn
                        changed += 1
                        break
                it += 1
            passes = passes + 1 if changed == 0 else 0
        sv = a > 1e-8
        self.alpha_, self.b_, self.sv_X, self.sv_y, self.sv_a = a, b, X[sv], y[sv], a[sv]
        self.n_support_ = int(sv.sum())
        return self

    def decision_function(self, X):
        return (self.sv_a * self.sv_y) @ rbf_kernel(self.sv_X, X, self.gamma) + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


def confusion(y_true, y_pred, labels=(0, 1)):
    M = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y_true, y_pred):
        M[labels.index(t), labels.index(p)] += 1
    return M
