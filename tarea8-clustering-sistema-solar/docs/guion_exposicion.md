# Guion de la exposición (≈ 9 minutos 10 segundos)

Los tiempos entre corchetes son lo que dura cada diapositiva; sobra casi un minuto para preguntas o para respirar. Si vas corto de tiempo, resume las diapositivas 4 y 9.

## Diapositiva 1 · Portada [0:15]

Buenos días. Les presento la Tarea 8: tomé una tabla de 265 cuerpos del Sistema Solar y le apliqué dos familias de algoritmos: no supervisados (K-Means y clustering jerárquico de Ward) y supervisados (LDA y SVM). Todo está programado desde cero con NumPy y verificado contra scikit-learn.

## Diapositiva 2 · Conclusiones [0:35]

El archivo trae 265 filas. Cada cuerpo tiene cuatro variables físicas: semieje mayor a, excentricidad e, radio medio R y masa M. Y una etiqueta, orbit_type: 0 si orbita el Sol, 1 si orbita un planeta. Después de limpiar quedan 162 cuerpos: 12 heliocéntricos y 150 satélites. Y el ejercicio tiene cuatro pasos: limpiar, K-Means, Ward, y LDA con SVM. Sobre esos pasos construí el resto de la exposición.

## Diapositiva 3 · Conclusiones [0:55]

Primer paso, la limpieza. El archivo tenía más suciedad de la que describe la guía. Uno: 111 excentricidades venían multiplicadas por mil; por ejemplo Io tenía 4 en vez de 0.004. Las corregí dividiendo entre mil. Dos: 83 radios valían 33, un valor de relleno. Tres, y esto lo encontré yo y no está en la guía: 83 masas valían exactamente 2.4 por 10 a la 16, otro relleno. Cuatro: tres cuerpos, el Sol y dos cometas, tenían semieje mayor cero, y el logaritmo de cero no existe. Para no inventar datos, descarté esas filas: 103 en total. Me quedan 162 cuerpos.

## Diapositiva 4 · Conclusiones [0:40]

Segundo, la escala. Estas variables abarcan órdenes de magnitud muy distintos: el semieje y el radio, cinco; la masa, dieciséis. Arriba, el histograma en unidades físicas: casi todo pegado al cero. Abajo, tras aplicar log diez a a, R y M, y luego Z-score a las cuatro. La excentricidad no lleva logaritmo porque está entre 0 y 0.75 y tiene ceros. Resultado: media cero, desviación uno, y cada variable aporta el 25 por ciento de la varianza.

## Diapositiva 5 · Conclusiones [1:10]

Tercero, K-Means, programado desde cero: inicialización k-means++, treinta reinicios e iteración de Lloyd. Su inercia coincide con la de scikit-learn en todos los k salvo el nueve, donde cae en otro mínimo local, apenas 0.14 más. Para elegir k uso el codo, que cae en k igual a 3, y la silueta, que también es máxima en 3: 0.581. Y los tres grupos tienen sentido físico. 108 satélites irregulares pequeños, lejanos y excéntricos. 42 satélites regulares, cercanos y casi circulares. Y 12 cuerpos heliocéntricos: los ocho planetas más Ceres, Eris, Plutón y Makemake.

## Diapositiva 6 · Conclusiones [1:10]

Cuarto, el clustering jerárquico de Ward, también desde cero con la recurrencia de Lance y Williams. Sus alturas coinciden con scipy hasta el decimal quince. Miren el dendrograma. La última fusión, a altura 23.7, une dos grupos: 53 cuerpos grandes y casi circulares, y 109 pequeños y excéntricos. Esa primera bifurcación la deciden sobre todo la excentricidad, el radio y la masa. La segunda fusión, a 17.8, separa los 12 cuerpos heliocéntricos de los 41 satélites regulares, y aquí manda el semieje mayor: 68 por ciento. O sea, lo que distingue a un planeta de sus lunas es la distancia al Sol. Y el corte en tres coincide con K-Means: ARI 0.89 entre ambos.

## Diapositiva 7 · Conclusiones [1:10]

Quinto, la parte supervisada: predecir orbit_type con LDA y con SVM de núcleo RBF, ambos programados desde cero. LDA resuelve el problema de autovalores de Fisher y da un solo eje. El SVM usa SMO, con C igual a 1 y gamma 0.05, que elegí por validación cruzada anidada de cinco pliegues con exactitud balanceada, porque solo hay 12 cuerpos de la clase cero. Resultado: con las cuatro variables, cero errores en los dos. Esto es porque el logaritmo del semieje mayor ya separa casi todo. Y ambos coinciden al cien por ciento con scikit-learn. Abajo, en la figura, ven qué pasa si quito el semieje y dejo solo radio y masa: ahí aparecen los errores.

## Diapositiva 8 · Conclusiones [1:10]

Primera pregunta: qué pasa si no limpio o no escalo. K-Means usa distancia euclidiana, y cada variable entra al cuadrado en sus propias unidades. La masa llega a 10 a la 27 kilogramos y la excentricidad no pasa de uno: sin escalar, la masa concentra el cien por ciento de la varianza. Escenario A: 160 cuerpos en un solo cluster y Júpiter y Saturno solos. Escenario B, con Z-score pero sin logaritmo: su ARI de 0.69 es engañoso, porque el cluster de 155 mezcla satélites con cinco cuerpos heliocéntricos. Escenario C, con los valores corruptos: ARI 0.04, y los clusters reflejan los errores de los datos, no la física. Conclusión: limpiar y escalar no es opcional.

## Diapositiva 9 · Conclusiones [0:40]

Tercera pregunta: supervisado contra no supervisado. El ARI mide qué tanto coinciden dos particiones. Con k igual a 3 es 0.29, que parece bajo, pero no es porque K-Means mezcle planetas con satélites. Al contrario: los 12 heliocéntricos forman un cluster idéntico a orbit_type cero. Lo que pasa es que K-Means parte a los 150 satélites en dos grupos, interiores y exteriores. Si se fusionaran, el ARI sería exactamente 1. Con k igual a 2, en cambio, aparecen juntos Ganymede y Titan con Mercury y Marte, porque en radio y masa son casi idénticos.

## Diapositiva 10 · Conclusiones [0:55]

Cuarta pregunta: frontera lineal contra frontera RBF. Con las cuatro variables, los dos aciertan todo. Para ver la limitación del hiperplano hay que mirar solo radio y masa, que es lo que muestra la figura. A la izquierda, LDA traza una recta; como todos los cuerpos siguen casi la misma curva de densidad, la recta deja del lado equivocado a los satélites más grandes, como Ganymede, Titan y Tritón, junto a Ceres, Plutón y Makemake: 10 errores. A la derecha, el SVM con núcleo RBF dibuja una isla alrededor de los planetas y baja los errores a 5 en validación cruzada. No llega a cero porque pares como Plutón y Tritón están a menos de una décima de desviación. La solución de fondo es incluir el semieje mayor.

## Diapositiva 11 · Conclusiones [0:30]

Para cerrar. Uno: el archivo tenía 103 filas corruptas y sin limpiar y escalar los clusters carecen de sentido. Dos: K-Means y Ward coinciden en tres regímenes físicos. Tres: con el semieje mayor, LDA y SVM aciertan todo; sin él, el núcleo RBF reduce los errores de 10 a 5. Cuatro: los cuatro algoritmos están programados desde cero y validados contra scikit-learn y scipy. El código, los datos y este informe están en el repositorio. Quedo atento a sus preguntas.
