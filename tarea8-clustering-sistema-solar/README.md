# Tarea 8 · Clustering y clasificación del Sistema Solar

Introducción a Métodos de Machine Learning.
Autores: Juan Esteban Martinez y Juan David Cuartas.

Se analiza la tabla `sol_objects` (265 cuerpos del Sistema Solar) con dos familias de algoritmos, todos programados desde cero con NumPy:

| Paso | Qué se hace | Algoritmo propio |
|---|---|---|
| 1 | Limpieza, `log10` y Z-score de `[a, e, R, M]` | – |
| 2 | Clustering no supervisado, codo y silueta | K-Means (k-means++, 30 reinicios) |
| 3 | Clustering jerárquico y dendrograma | Ward (recurrencia de Lance–Williams) |
| 4 | Clasificación de `orbit_type` | LDA (Fisher) y SVM RBF (SMO) |

`scikit-learn` y `scipy` se usan solo para verificar las implementaciones propias, calcular el ARI y la silueta, y dibujar el dendrograma.

## Datos

El análisis parte de `data/sol_objects_corregido.xlsx`, el libro donde los errores del archivo original (`data/sol_objects.ods`) se corrigieron contra JPL y Wikipedia. El detalle de la verificación está en `docs/Reporte_verificacion_dataset.pdf`. El original se conserva porque el script lo usa para contar los errores y para la Pregunta 1.

Errores del original: 111 excentricidades multiplicadas por 1000, un radio de 33 km repetido en 83 filas, una masa de 2.4·10¹⁶ kg repetida en 83 filas, 10 lunas de Saturno con el diámetro en lugar del radio y 3 filas con a = 0.

## Resultados principales

- Limpieza: de 265 filas quedan **207** (40 con `orbit_type` 0 y 167 con 1). Se descartan 58 que siguen sin dato confiable: 35 con radio o masa de relleno, 20 sin masa medida, 2 con radio y masa contradictorios y el Sol (a = 0).
- K-Means: el codo y la silueta dan **k = 3** (silueta 0.521). Los grupos son 109 satélites irregulares, 57 satélites regulares y 41 cuerpos grandes (35 de los 40 heliocéntricos y 6 satélites grandes como Ganymede y Titan). ARI frente a `orbit_type`: 0.324.
- Ward: la última fusión (25.8) separa 108 cuerpos pequeños de 99 grandes; la anterior (20.0) separa 37 cuerpos grandes de 62 satélites regulares, y ahí pesa el semieje mayor (87 %). Con el corte en k = 3, el grupo de 37 es puro (todos orbitan el Sol). ARI 0.398; correlación cofenética 0.746; coincide con K-Means (ARI 0.859).
- LDA y SVM RBF, con validación cruzada anidada de 5 pliegues y exactitud balanceada: con las cuatro variables, 1 error (LDA, Mercury) y 0 (SVM). Solo con (R, M): 35 y 24 errores. Solo con a: 4 y 1.
- PCA sobre las variables escaladas: PC1 56.8 % (casi tamaño) y PC2 29.8 % (casi distancia), 86.6 % entre los dos y 99.9 % con tres. Agrupar sobre 3 o 4 componentes da exactamente los mismos clusters; con 2 cambian poco (K-Means ARI 0.89 frente al original).
- Pregunta 1: sin log ni Z-score, la masa concentra el 100 % de la varianza y K-Means deja a Júpiter y Saturno solos. Con los valores corruptos del original (262 filas), el ARI cae a 0.04.

## Estructura

```
├── data/
│   ├── sol_objects_corregido.xlsx   tabla corregida (base del análisis)
│   └── sol_objects.ods              archivo original
├── src/
│   ├── tarea8_lib.py                carga, limpieza, K-Means, Ward, LDA y SVM (NumPy)
│   ├── tarea8_main.py               ejecuta los 4 pasos y genera resultados/
│   └── tarea8_pca.py                PCA: varianza explicada y figura en 2D (se ejecuta después)
├── resultados/                      figuras, results.json y CSV con los clusters
└── docs/
    ├── Tarea8_informe.pdf           informe con las respuestas a las 4 preguntas
    ├── Tarea8_presentacion.pptx     presentación de unos 10 minutos (con notas)
    ├── Tarea8_presentacion.pdf
    ├── guion_exposicion.md          guion con los tiempos por diapositiva
    ├── guion_juan_kmeans_ward.md    guion de la parte de K-Means, PCA, Ward y preguntas 1 a 3
    └── Reporte_verificacion_dataset.pdf   verificación de los datos
```

## Cómo ejecutarlo

Requiere Python 3.10 o superior.

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python src/tarea8_main.py
```

Después, `python src/tarea8_pca.py` calcula el PCA y genera `resultados/fig11_pca.png` y `resultados/pca.json` (tarda unos segundos).

Sin argumentos usa `data/sol_objects_corregido.xlsx` y escribe en `resultados/`. Tarda entre 5 y 9 minutos por la validación cruzada anidada y las repeticiones con distintas semillas. También se pueden indicar las rutas: `python src/tarea8_main.py ruta/archivo.xlsx carpeta_salida`.

## Verificación contra librerías

| Implementación propia | Referencia | Resultado |
|---|---|---|
| K-Means | `sklearn.cluster.KMeans` | diferencia máxima de inercia 1.7 (otro mínimo local) |
| Ward | `scipy.cluster.hierarchy.linkage` | diferencia máxima de alturas 2·10⁻¹⁵ |
| LDA | `LinearDiscriminantAnalysis` | mismas predicciones en 500 puntos aleatorios |
| SVM RBF (SMO) | `sklearn.svm.SVC` | mismas predicciones en 500 puntos aleatorios |

El número exacto de vectores de soporte puede variar en uno o dos entre máquinas por el redondeo del optimizador; las predicciones no cambian.

## Limitaciones

- La clase 0 queda con 40 cuerpos y la 1 con 167, así que las matrices de confusión de la clase 0 se apoyan en pocos casos. Por eso se usa exactitud balanceada.
- En la tabla corregida siguen pendientes 17 lunas sin confirmar y 2 con datos contradictorios (Rosalind y Perdita); unas 19 no tienen masa publicada. Esas filas se excluyen.
- Cinco asteroides pequeños (Toutatis, Eros, Itokawa, Gaspra, Bennu) caen en el grupo de los irregulares y seis lunas grandes en el de los planetas: K-Means agrupa por tamaño y distancia, no por quién orbita a quién.
