# Guion de Juan Esteban: K-Means, Ward y las preguntas 1, 2 y 3

Te corresponden estas diapositivas de la presentación: 5 y 6 (K-Means), 7 (PCA), 8 (Ward y la Pregunta 2), 10 (Pregunta 1) y 11 (Pregunta 3). Tiempo total: unos 5 minutos 40 segundos. Las preguntas 2, 1 y 3 van en ese orden aquí para que el discurso fluya, pero en la presentación actual las diapositivas 10 y 11 vienen después de la 9, que es de tu compañero. Conviene decidir si se reordena el archivo.

## Ward en pocas palabras (para que lo domines antes de hablar)

**Qué hace.** Empieza con cada cuerpo como su propio grupo (207 grupos). En cada paso une los dos grupos que, al juntarse, hacen crecer menos la dispersión interna total. Repite hasta que queda uno solo. El resultado es un árbol, el dendrograma.

**El criterio de enlace.** Para unir grupos hay que definir qué es la "distancia entre dos grupos". Los criterios más comunes son:

- Enlace simple: la distancia entre los dos cuerpos más cercanos de cada grupo. Tiende a formar cadenas largas y mezclar grupos distintos.
- Enlace completo: la distancia entre los dos más lejanos. Forma grupos compactos, pero un solo cuerpo extremo lo desvía mucho.
- Enlace promedio: el promedio de todas las distancias entre pares. Es un punto medio entre los dos anteriores.
- Ward: no mide distancias entre puntos, sino cuánto aumenta la suma de cuadrados dentro de los grupos si se unen. Es el mismo criterio que minimiza K-Means (la inercia, o WCSS).

Elegimos Ward por eso: los dos métodos persiguen el mismo objetivo, así que sus resultados se pueden comparar de forma justa, y Ward forma grupos compactos sin las cadenas del enlace simple. Su límite es que favorece grupos redondeados y de tamaño parecido, y que exige distancia euclidiana (por eso trabajamos con los datos escalados).

**La altura.** Cada unión del árbol tiene una altura, que es el costo de esa unión. Si A y B son dos grupos con n_A y n_B cuerpos y centroides c_A y c_B, el aumento de dispersión es n_A·n_B/(n_A+n_B) · |c_A − c_B|², y la altura que dibujamos (la misma que usa scipy) es la raíz cuadrada del doble de ese aumento. Dos consecuencias prácticas:

- Para dos cuerpos sueltos, la altura es simplemente la distancia entre ellos en el espacio escalado. Por eso Júpiter y Saturno se unen a 0.26: son casi iguales en las cuatro variables.
- Los grupos grandes cuestan más de unir, porque el factor n_A·n_B/(n_A+n_B) crece con el tamaño. Por eso las uniones de arriba son altas.

**Cómo se lee el corte.** Una unión alta significa que se están juntando grupos muy distintos. Se corta el árbol donde hay un salto grande entre una unión y la siguiente. Aquí las dos últimas uniones son 25.8 y 20.0, y la que sigue ronda 10.7. Ese salto de 10.7 a 20 es lo que indica tres grupos. La línea punteada del dendrograma marca el corte.

**Qué significan los porcentajes por variable.** En cada unión, es la parte de la diferencia al cuadrado entre los centroides de los dos grupos que aporta cada variable. En la última unión pesan la excentricidad (40 %), el radio (29 %) y la masa (27 %); el semieje solo 4.5 %. En la anterior el semieje pesa 87 %.

## Diapositiva 5 · El codo y la silueta dicen k = 3 [0:50]

Programamos K-Means desde cero: inicialización k-means++, treinta reinicios y la iteración de Lloyd. Para elegir k usamos dos criterios.

El primero es el codo. La inercia mide qué tan apretados quedan los grupos y siempre baja cuando subimos k, así que buscamos el punto donde deja de compensar. Los valores son 828, 463, 284, 223 y 173 para k de 1 a 5, y el quiebre está en 3.

El segundo es la silueta, que compara qué tan cerca está cada cuerpo de su propio grupo frente al grupo vecino. Es máxima en k = 3, con 0.521. Con k = 4 da 0.517, casi igual, así que la diferencia es pequeña. Nos quedamos con 3 porque el codo también apunta ahí y los grupos tienen sentido físico.

Para verificar, comparamos la inercia con la de scikit-learn y la diferencia máxima es de 1.7.

## Diapositiva 6 · K-Means con k = 3 [0:50]

Con k = 3 salen tres grupos.

- 109 satélites irregulares: pequeños (radio mediano de 3 km), a unos veinte millones de kilómetros de su planeta y con órbitas muy excéntricas, de 0.26.
- 57 satélites regulares: cercanos, a unos 140 mil km, y casi circulares, con excentricidad de 0.002.
- 41 cuerpos grandes: planetas, planetas enanos, asteroides grandes y algunas lunas masivas.

El tercer grupo no coincide del todo con orbit_type. Tiene 35 de los 40 cuerpos que orbitan el Sol, pero también seis satélites grandes: Ganymede, Callisto, Himalia, Titan, Iapetus y Phoebe. Y cinco asteroides pequeños (Toutatis, Eros, Itokawa, Gaspra y Bennu) caen con los irregulares. K-Means agrupa por tamaño y distancia, no por quién orbita a quién.

## Diapositiva 7 · PCA: los tres grupos en dos dimensiones [0:35]

Para ver los datos en dos dimensiones aplicamos PCA sobre las cuatro variables ya escaladas. El PCA gira los ejes y los ordena por la varianza que explican. El primer componente, 57 %, es casi tamaño: pesan el radio y la masa. El segundo, 30 %, es casi distancia al cuerpo central: pesa el semieje mayor. Entre los dos conservan el 87 %.

A la izquierda los puntos van coloreados por K-Means y a la derecha por orbit_type. Si agrupamos sobre tres componentes, que conservan el 99.9 %, salen exactamente los mismos grupos; con dos cambian poco.

**Cómo leer la gráfica.** Cada punto es un cuerpo. Los irregulares (azul) quedan a la izquierda, los regulares (naranja) abajo y los planetas y lunas grandes (verde) arriba a la derecha. En el panel de la derecha, los naranjas son los cuerpos que orbitan el Sol: se ve que el grupo verde de la izquierda no coincide del todo con ellos, porque las lunas grandes (Ganymede, Titan) caen cerca de los planetas.

**Si preguntan "¿en qué dimensión pintaron?"** En 2D, con los dos primeros componentes, que explican el 86.6 % de la varianza. Con 3 componentes sería el 99.9 %.

**Si preguntan "¿por qué no agruparon sobre los componentes?"** Porque el PCA es una rotación y no cambia las distancias: con 4 o con 3 componentes los clusters son idénticos. Con solo 2 se pierde el 13 % de la varianza y los grupos cambian algo (K-Means 47/52/108, ARI 0.89 frente al original; Ward 47/57/103). Por eso agrupamos sobre las cuatro variables escaladas y usamos el PCA para visualizar.

**Si preguntan "¿el PCA normaliza?"** No. La normalización es el logaritmo más el Z-score, y se hace antes. El PCA se aplica a datos ya escalados.

## Diapositiva 8 · Ward y la Pregunta 2: interpretación del dendrograma [1:30]

El clustering jerárquico de Ward también lo programamos desde cero, con la recurrencia de Lance y Williams. Sus alturas coinciden con las de scipy hasta el decimal quince.

Ward empieza con cada cuerpo solo y va uniendo, en cada paso, el par de grupos que menos aumenta la dispersión interna. Es el mismo criterio que minimiza K-Means, por eso los dos métodos se pueden comparar. La altura de cada unión es el costo de esa unión: una altura baja significa que se juntan cuerpos muy parecidos, una alta, que se juntan cosas muy distintas.

Para interpretar el árbol, leemos de abajo hacia arriba. Los cuerpos que se unen primero son los que se parecen más: Júpiter y Saturno se juntan a 0.26 y Tierra y Marte a 0.73, mientras que Júpiter y la Tierra solo se unen a 2.9. Eso indica que el árbol agrupa cuerpos de la misma naturaleza, y que los tres grupos no son un accidente de K-Means.

En la parte alta hay dos uniones grandes. La última, a 25.8, une 108 cuerpos pequeños, lejanos y excéntricos con 99 grandes. Eso lo deciden la excentricidad, el radio y la masa, y casi nada el semieje mayor, que pesa 4.5 %. La anterior, a 20, separa 37 cuerpos grandes de 62 satélites regulares, y ahí manda el semieje mayor, con 87 %: lo que distingue a un planeta de las lunas regulares es la distancia al cuerpo central.

Como hay un salto grande entre esas dos uniones y la siguiente, que está cerca de 10, cortamos en tres grupos. El de 37 es puro: todos orbitan el Sol. Ward coincide con K-Means (ARI 0.86), y su correlación cofenética es 0.75, o sea que el árbol respeta bastante bien las distancias originales.

## Diapositiva 10 · Pregunta 1: qué pasa si no limpiamos o no escalamos [1:00]

K-Means usa la distancia euclidiana, y cada variable entra al cuadrado y en sus propias unidades. La masa llega a 10²⁷ kilogramos y la excentricidad no pasa de 1. Sin escalar, la masa concentra el 100 % de la varianza y K-Means solo la mira.

Probamos cuatro escenarios, además de la referencia. En el A, con los datos limpios pero sin logaritmo ni Z-score, 205 cuerpos quedan en un solo cluster y Júpiter y Saturno quedan solos. En el B, con Z-score pero sin logaritmo, el ARI es 0.33, parecido al de la referencia, pero engaña: el cluster grande mezcla los 167 satélites con 28 cuerpos que orbitan el Sol, y el ARI no lo detecta. En el C, escalando bien pero con los valores corruptos del original, el ARI cae a 0.04: 79 de los 81 radios de relleno caen en el mismo cluster sin relación con el tamaño real, así que los grupos reflejan los errores del archivo y no la física. El D, con los datos crudos del original, repite el problema del A.

Conclusión: limpiar y escalar no es opcional.

## Diapositiva 11 · Pregunta 3: orbit_type frente a K-Means [0:45]

El ARI mide qué tanto coinciden dos agrupaciones: uno es acuerdo total, cero es lo esperable por azar. Frente a orbit_type, K-Means con k = 3 da 0.32 y Ward 0.40. Parece bajo por dos razones.

Primero, K-Means encuentra más estructura que la etiqueta: parte a los 167 satélites en irregulares y regulares, y orbit_type los trata como una sola clase. Segundo, agrupa por tamaño y distancia, así que mezcla seis satélites grandes con los cuerpos que orbitan el Sol, y manda cinco asteroides pequeños con los irregulares. Ward lo hace mejor porque su grupo de 37 es puro.

Que no coincidan no es un fallo. El aprendizaje supervisado responde cómo predecir una etiqueta conocida; el no supervisado muestra qué grupos hay en los datos.

## Posibles preguntas

**¿Por qué Ward y no enlace simple, completo o promedio?**
Ward minimiza el aumento de la varianza interna, que es lo mismo que optimiza K-Means, y forma grupos compactos. El enlace simple tiende a encadenar cuerpos y el completo se desvía con un solo cuerpo extremo. Como contrapartida, Ward favorece grupos redondeados y de tamaño parecido.

**¿Qué significa la altura en el dendrograma?**
El costo de unir dos grupos, es decir, cuánto crece la dispersión interna. Una altura grande significa que se están juntando cosas muy distintas.

**¿Cómo decidieron cortar en tres grupos?**
Por el salto entre las uniones: las dos últimas están a 25.8 y 20.0 y la siguiente cerca de 10. Además coincide con el codo y la silueta de K-Means.

**¿Cuál es la diferencia práctica entre K-Means y Ward?**
K-Means necesita k de entrada y depende de la inicialización (por eso usamos treinta reinicios). Ward no necesita k ni azar: construye el árbol completo y el corte se elige después.

**¿Por qué k = 3 y no 4?**
La silueta es casi igual (0.521 contra 0.517), pero el codo cae en 3 y con 3 los grupos se interpretan físicamente: irregulares, regulares y grandes.

**¿Qué es la silueta?**
Para cada cuerpo, compara la distancia media a su grupo con la distancia media al grupo más cercano. Va de −1 a 1: cerca de 1 está bien ubicado, negativo probablemente está en el grupo equivocado. Las cinco siluetas negativas son Ganymede, Callisto, Himalia, Titan e Iapetus.

**¿Por qué el ARI es bajo si K-Means "funciona"?**
Porque se compara con orbit_type, que solo tiene dos clases, y K-Means encuentra más estructura que esa etiqueta. No es un fallo, son preguntas distintas.

**¿Qué pasa si no se escala?**
Es la Pregunta 1: la masa concentra el 100 % de la varianza y K-Means deja a Júpiter y Saturno solos.
