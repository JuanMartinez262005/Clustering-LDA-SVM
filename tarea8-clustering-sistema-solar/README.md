# Tarea 8 · Clustering y clasificación del Sistema Solar

Introducción a Métodos de Machine Learning. Se analiza el archivo `sol_objects.ods` (265 cuerpos del Sistema Solar) con dos familias de algoritmos, **todos programados desde cero con NumPy**:

| Paso | Qué se hace | Algoritmo propio |
|---|---|---|
| 1 | Limpieza, `log10` y Z-score de `[a, e, R, M]` | – |
| 2 | Clustering no supervisado, codo y silueta | K-Means (k-means++, 30 reinicios) |
| 3 | Clustering jerárquico y dendrograma | Ward (recurrencia de Lance–Williams) |
| 4 | Clasificación de `orbit_type` | LDA (Fisher) y SVM RBF (SMO) |

`scikit-learn` y `scipy` se usan **solo para verificar** las implementaciones propias, calcular el ARI y la silueta, y dibujar el dendrograma.

## Resultados principales

- Limpieza: 265 → **162** cuerpos (12 con `orbit_type` 0 y 150 con 1). Se descartan 103 filas: radio = 33, masa de relleno 2.4·10¹⁶ kg, y semieje a = 0. Además, 111 excentricidades ≥ 1 se dividen entre 1000.
- K-Means: el codo y la silueta dan **k = 3** (WCSS 202.1, silueta 0.581): 108 satélites irregulares pequeños, 42 satélites regulares y 12 cuerpos heliocéntricos.
- Ward: la última fusión (23.70) separa 53 cuerpos grandes de 109 pequeños; la anterior (17.76) separa los 12 heliocéntricos de los 41 satélites regulares. Correlación cofenética 0.83.
- LDA y SVM RBF: **0 errores** en validación cruzada anidada de 5 pliegues con las cuatro variables. Con solo (R, M): LDA 10 errores, SVM 5.

## Estructura

```
├── data/sol_objects.ods           datos de entrada
├── src/
│   ├── tarea8_lib.py              carga, limpieza, K-Means, Ward, LDA y SVM (NumPy)
│   └── tarea8_main.py             ejecuta los 4 pasos y genera resultados/
├── resultados/                    figuras fig01–fig08, results.json y CSV con clusters
└── docs/
    ├── Tarea8_informe.pdf         informe con las respuestas a las 4 preguntas
    ├── Tarea8_mapa_mental.pdf     mapa mental
    ├── Tarea8_presentacion.pptx   presentación de 10 minutos (con notas del orador)
    ├── Tarea8_presentacion.pdf
    └── guion_exposicion.md        guion con los tiempos por diapositiva
```

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python src/tarea8_main.py
```

Sin argumentos usa `data/sol_objects.ods` y escribe en `resultados/` (tarda unos 3 minutos por la validación cruzada anidada). También se puede indicar otra ruta: `python src/tarea8_main.py ruta/archivo.ods carpeta_salida`.

## Verificación contra librerías

| Implementación propia | Referencia | Resultado |
|---|---|---|
| K-Means | `sklearn.cluster.KMeans` | inercia idéntica para k = 1 a 10, salvo k = 9 (0.14 mayor, otro mínimo local) |
| Ward | `scipy.cluster.hierarchy.linkage` | diferencia máxima de alturas 4·10⁻¹⁵ |
| LDA | `LinearDiscriminantAnalysis` | mismas predicciones en 500 puntos aleatorios |
| SVM RBF (SMO) | `sklearn.svm.SVC` | mismas predicciones en 500 puntos aleatorios |

Nota: el número exacto de vectores de soporte del SVM puede variar en uno o dos entre máquinas (por el redondeo numérico del optimizador). Las predicciones y los errores no cambian.

## Limitaciones

Solo 12 cuerpos tienen `orbit_type` 0, así que las matrices de confusión de esa clase se apoyan en pocos casos. Descartar las filas con masa de relleno es una decisión propia: la guía solo menciona el radio y la excentricidad.
