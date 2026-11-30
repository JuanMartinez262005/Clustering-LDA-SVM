# Guion de la exposición

Juan Esteban Martinez · Juan David Cuartas

Tiempo total: unos 9 minutos 55 segundos. El número entre corchetes es lo que dura cada diapositiva.

## 1. Portada  [0:15]

Buenos días. Presentamos la Tarea 8. Tomamos una tabla de 265 cuerpos del Sistema Solar y le aplicamos dos familias de algoritmos: no supervisados, que son K-Means y el clustering jerárquico de Ward, y supervisados, que son LDA y SVM. Los cuatro los programamos desde cero con NumPy y los comparamos con scikit-learn.

## 2. Conclusiones  [0:30]

La tabla tiene 265 filas. Cada cuerpo se describe con cuatro variables: el semieje mayor a, la excentricidad e, el radio medio R y la masa M, y una etiqueta, orbit_type: 0 si orbita el Sol y 1 si orbita un planeta. Tras limpiar quedan 207 cuerpos, 40 y 167. El trabajo tiene cuatro pasos: limpiar y escalar, K-Means, Ward, y LDA con SVM.

## 3. Conclusiones  [0:55]

El archivo original tenía varios errores. Ciento once excentricidades venían multiplicadas por mil: Io figuraba con 4 en vez de 0.004. Había un radio de 33 km y una masa de 2.4 por diez a la dieciséis repetidos en 83 filas cada uno, valores de relleno que aparecían en cuerpos de tamaños muy distintos. Diez lunas de Saturno traían el diámetro en la columna del radio. Y el Sol y dos cometas tenían semieje cero. Corregimos todo contra JPL y Wikipedia y quedó el libro corregido. De ahí descartamos 58 filas que siguen sin dato confiable: 35 con relleno, 20 sin masa medida, 2 contradictorias y el Sol. Nos quedan 207 cuerpos.

## 4. Conclusiones  [0:30]

Segundo, la escala. Estas variables tienen órdenes de magnitud muy distintos: el semieje y el radio abarcan unos seis, y la masa casi diecisiete. Arriba, el histograma original, casi todo pegado al cero. Abajo, tras log diez en a, R y M, y Z-score en las cuatro. El Z-score es restar la media y dividir por la desviación. La excentricidad no lleva logaritmo porque tiene ceros. Cada variable aporta el 25 por ciento de la varianza.

## 5. Conclusiones  [0:50]

Tercero, K-Means, programado desde cero con inicialización k-means++, treinta reinicios e iteración de Lloyd. Para elegir k usamos dos criterios. El codo: la inercia mide qué tan apretados están los grupos y siempre baja al subir k, así que buscamos el punto donde deja de compensar; cae en k igual a 3. Y la silueta, que compara qué tan cerca está cada cuerpo de su grupo frente al grupo vecino: es máxima en 3, con 0.521. Hay que decir que con k igual a 4 es casi igual, 0.517, así que la diferencia es pequeña.

## 6. Conclusiones  [0:50]

Con k igual a 3 salen tres grupos. 109 satélites irregulares: pequeños, a unos veinte millones de kilómetros de su planeta y con órbitas muy excéntricas. 57 satélites regulares: cercanos y casi circulares. Y 41 cuerpos grandes: planetas, enanos, asteroides grandes y algunas lunas masivas. El tercer grupo no coincide del todo con orbit_type: tiene 35 de los 40 cuerpos que orbitan el Sol, pero también seis satélites grandes como Ganymede y Titan, y cinco asteroides pequeños caen con los irregulares. K-Means agrupa por tamaño y distancia, no por quién orbita a quién.

## 7. Conclusiones  [0:35]

Para ver los datos en dos dimensiones aplicamos PCA sobre las cuatro variables ya escaladas. El PCA gira los ejes y los ordena por la varianza que explican. El primer componente, 57 por ciento, es casi tamaño: pesan el radio y la masa. El segundo, 30 por ciento, es casi distancia al cuerpo central: pesa el semieje mayor. Entre los dos conservan el 87 por ciento. A la izquierda los puntos van coloreados por K-Means y a la derecha por orbit_type. Si agrupamos sobre tres componentes, que conservan el 99.9 por ciento, salen exactamente los mismos grupos; con dos cambian poco.

## 8. Conclusiones  [1:10]

Cuarto, el clustering jerárquico de Ward, también desde cero con la recurrencia de Lance y Williams; sus alturas coinciden con scipy hasta el decimal quince. Empieza con cada cuerpo solo y va uniendo el par que menos desorden agrega. La altura es el costo de cada unión. La última fusión, a 25.8, une 108 cuerpos pequeños y excéntricos con 99 grandes; eso lo deciden la excentricidad, el radio y la masa, casi nada el semieje. La anterior, a 20, separa 37 cuerpos grandes de 62 satélites regulares, y ahí manda el semieje mayor, 87 por ciento. Al cortar en tres, el grupo de 37 es puro: todos orbitan el Sol. Coincide con K-Means, ARI 0.86.

## 9. Conclusiones  [1:10]

Quinto, la parte supervisada: predecir orbit_type con LDA y con SVM de núcleo RBF, ambos programados desde cero. LDA resuelve el problema de autovalores de Fisher y da un solo eje. El SVM usa SMO, con C igual a 1 y gamma 0.25, elegidos por validación cruzada anidada de cinco pliegues con exactitud balanceada, porque la clase cero tiene solo 40 cuerpos. Resultado con las cuatro variables: LDA se equivoca en uno solo, Mercurio, y el SVM en ninguno. La razón es el semieje mayor: el satélite más lejano, Neso, está a 5 por diez a la siete kilómetros y el cuerpo heliocéntrico más cercano, Mercurio, a 5.8. Si usamos solo radio y masa, los errores suben a 35 y 24.

## 10. Conclusiones  [1:00]

Primera pregunta: qué pasa si no limpiamos o no escalamos. K-Means usa distancia euclidiana, y cada variable entra al cuadrado en sus propias unidades. La masa llega a diez a la veintisiete kilogramos y la excentricidad no pasa de uno: sin escalar, la masa concentra el cien por ciento de la varianza. Escenario A: 205 cuerpos en un solo cluster y Júpiter y Saturno solos. Escenario B, con Z-score pero sin logaritmo: su ARI de 0.33 parece bueno, pero el cluster de 195 mezcla todos los satélites con 28 cuerpos heliocéntricos. Escenario C, con los valores corruptos del original: ARI 0.04, los grupos reflejan los errores y no la física. Limpiar y escalar no es opcional.

## 11. Conclusiones  [0:45]

Tercera pregunta: supervisado contra no supervisado. El ARI mide qué tanto coinciden dos particiones; uno es acuerdo total. Con K-Means y k igual a 3 es 0.32, y con Ward 0.40. Parece bajo por dos razones. Primero, K-Means encuentra más estructura que la etiqueta: parte a los 167 satélites en irregulares y regulares, y orbit_type los trata como uno solo. Segundo, mezcla seis satélites grandes con los cuerpos heliocéntricos, y cinco asteroides pequeños con los irregulares, porque agrupa por tamaño y distancia. Ward lo hace mejor: su grupo de 37 es puro. Que no coincidan no es un fallo: el supervisado predice una etiqueta conocida y el no supervisado muestra los grupos que hay.

## 12. Conclusiones  [0:55]

Cuarta pregunta: frontera lineal contra frontera RBF. Con las cuatro variables los dos casi aciertan todo. Para ver la limitación del hiperplano hay que mirar solo radio y masa, que es lo que muestra la figura. A la izquierda, LDA traza una recta, pero los cuerpos siguen una curva, y la recta deja 35 errores. A la derecha, el SVM RBF dibuja una frontera curva y baja a 24. No llega a cero porque hay pares de cuerpos de clases distintas casi idénticos en radio y masa: el asteroide Ida y la luna Siarnaq, Hygiea y la luna Vanth, Quaoar y Dione. Con C igual a 100 y gamma 4 la frontera hasta forma islas, que ya se parece a memorizar. Lo que separa las clases es el semieje mayor.

## 13. Conclusiones  [0:30]

Para cerrar. Uno: el archivo original tenía errores en excentricidad, radio y masa, y sin corregirlos y escalar los grupos carecen de sentido. Dos: K-Means y Ward coinciden en tres grupos físicos. Tres: con el semieje mayor, LDA y SVM casi no fallan; con solo radio y masa fallan 35 y 24 cuerpos de 207. Cuatro: los cuatro algoritmos están programados desde cero y verificados contra scikit-learn y scipy. Gracias, quedamos atentos a sus preguntas.
