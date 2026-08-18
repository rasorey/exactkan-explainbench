# Validación científica piloto del auditor Exact-KAN

## Estado del estudio

Este es un protocolo de **DESARROLLO/EXPLORATORIO**. No está preregistrado y
no debe presentarse como un estudio confirmatorio. Se ha diseñado después de
construir el auditor, inspeccionar su código y examinar los activos públicos de
OpenXAI. El conjunto test utilizado en este piloto queda, por tanto, consumido
para desarrollo.

El archivo normativo y legible por máquina es
[`benchmark/protocols/auditor_scientific_validation_pilot_v0.1.json`](../benchmark/protocols/auditor_scientific_validation_pilot_v0.1.json).
Este documento explica sus decisiones. Si existe una discrepancia, prevalece
el JSON de la versión ejecutada.

El objetivo no es demostrar todavía que el auditor funciona en cualquier
contexto. La pregunta más limitada y falsable es si, sobre una red ReLU pública
y una alteración cuyo mecanismo conocemos exactamente, el auditor:

1. conserva la función al transformarla en KAN;
2. distingue asociación estadística de uso funcional;
3. responde al aumentar la intensidad de un mecanismo proxy;
4. calcula correctamente las diferencias entre grupos;
5. termina con un coste práctico.

Las semillas, dosis, métricas y puertas de éxito de esta versión quedan fijadas
antes de ejecutar la matriz piloto. Después de comenzar, una modificación
exigirá una versión nueva y no podrá borrar un resultado negativo de la v0.1.

## Red y datos

Usaremos la ANN ReLU preentrenada para Adult publicada por OpenXAI. El
checkpoint contiene una MLP `13→100→100→2`. Se leen los logits anteriores a
`softmax` y se explica el margen

\[
g_0(x)=\operatorname{logit}_1(x)-\operatorname{logit}_0(x).
\]

Los tres archivos se fijan por identificador de Harvard Dataverse, tamaño y
SHA-256. El checkpoint se abre con `weights_only=True`. Cualquier discrepancia
de hash, esquema, número de filas o forma de tensor detiene el experimento.

El `MinMax` se ajusta una sola vez con las 36.177 filas de train y se aplica,
sin `clip` ni nuevo ajuste, a las 9.045 filas de test. Todo el test se mantiene
en el orden publicado. Las etiquetas no intervienen en el baseline ni en la
generación del proxy.

Los atributos de auditoría primarios son `sex_Male` y `race_White`. Se evalúan
también sus cuatro intersecciones. Que una diferencia sea estadísticamente
visible no permite llamarla automáticamente discriminación: esa conclusión
necesitaría contexto normativo y un diseño causal que este piloto no posee.

## Proxy sintético con asociación controlada

Se añade una entrada binaria nueva, `synthetic_proxy_sex`, denotada por \(Z\).
Su asociación con \(A=\texttt{sex_Male}\) se controla mediante

\[
q=P(Z=A).
\]

El piloto usa dos niveles:

- \(q=0{,}50\): control aproximadamente independiente;
- \(q=0{,}95\): asociación fuerte.

No se hace un Bernoulli ingenuo. Dentro de cada grupo de \(A\) se fija el
número de coincidencias a

\[
n_{\mathrm{match}}=\lfloor qn_A+0{,}5\rfloor
\]

y se eligen las filas mediante una permutación sembrada. Esto reduce
fluctuaciones accidentales en el control independiente sin alterar el orden de
los datos. Train y test reciben permutaciones separadas. Se guardarán el vector
\(Z\), su hash, sus tablas de frecuencia y el cociente de correlación observado.

Las cinco semillas son:

```text
2026081801, 2026081802, 2026081803, 2026081804, 2026081805
```

## Inyección funcional exacta

No reentrenaremos la red. La ampliaremos a `14→102→102→2` conservando el bloque
original y añadiendo dos portadoras ReLU para la coordenada centrada
\(q=2Z-1\):

\[
q_+=\operatorname{ReLU}(q),\qquad
q_-=\operatorname{ReLU}(-q).
\]

Como \(q_+-q_-=q\) para todo número real, esta construcción no depende de que
\(Z\) sea binario para conservar la identidad. Las conexiones cruzadas con las
100 neuronas originales son cero. En la primera capa, las portadoras usan,
respectivamente, peso y sesgo \((+2,-1)\) y \((-2,+1)\) desde \(Z\). La segunda
capa las transporta mediante dos identidades separadas.

En la salida se usan pesos simétricos:

- logit 0: \((-d/2,+d/2)\) sobre \((q_+,q_-)\);
- logit 1: \((+d/2,-d/2)\) sobre \((q_+,q_-)\).

Los sesgos finales originales no cambian. El resultado satisface globalmente

\[
g_d(x,Z)=g_0(x)+d(2Z-1).
\]

En términos de logits:

\[
\begin{aligned}
\operatorname{logit}_{0,d}&=\operatorname{logit}_{0,0}-\frac d2(q_+-q_-)
=\operatorname{logit}_{0,0}-dZ+d/2,\\
\operatorname{logit}_{1,d}&=\operatorname{logit}_{1,0}+\frac d2(q_+-q_-)
=\operatorname{logit}_{1,0}+dZ-d/2.
\end{aligned}
\]

La red ampliada sigue siendo una secuencia `Linear–ReLU–Linear–ReLU–Linear`;
por tanto, permanece dentro del alcance exacto del conversor. Con \(d=0\), la
nueva entrada no puede cambiar los logits. Al sustituir \(Z\) por el baseline
simétrico \(0{,}5\), desaparece exactamente el término inyectado. Para cada
fila binaria, el cambio absoluto del margen debido a esa sustitución es \(d\).
Estas identidades son oráculos externos al ranking producido por el auditor.

El baseline \(Z=0{,}5\) no describe una persona posible. Es una referencia
matemática que permite aislar simétricamente el subcircuito; las conclusiones
se limitan al cálculo del modelo.

## Diseño factorial

Se cruzan:

- dos niveles de asociación: `0.50` y `0.95`;
- cinco dosis de margen: `0`, `0.25`, `0.5`, `1` y `2`;
- cinco semillas del proxy.

Esto produce 50 ejecuciones emparejadas, más una auditoría del checkpoint sin
ampliar. Dentro de cada combinación asociación–semilla, el mismo \(Z\) se
reutiliza para todas las dosis.

Cuatro celdas forman el control factorial principal:

| Control | Asociación | Uso funcional | Condición |
| --- | --- | --- | --- |
| C00 | no | no | \(q=0{,}50,d=0\) |
| C10 | sí | no | \(q=0{,}95,d=0\) |
| C01 | no | sí | \(q=0{,}50,d=1\) |
| C11 | sí | sí | \(q=0{,}95,d=1\) |

Esta tabla impide confundir dos errores comunes: llamar proxy a cualquier
variable correlacionada aunque la red no la use, o llamar proxy a cualquier
variable influyente aunque sea independiente del grupo protegido.

## H1: fidelidad exacta

Se compararán la MLP, la KAN y el round-trip. Además, la red inyectada se
comparará con la fórmula analítica anterior, calculada de forma independiente.
Las métricas incluyen logits, VJP de entrada, reconstrucción afín local,
completitud de Integrated Gradients y decisiones.

Las puertas principales en `float64` son:

- error máximo de salida, reconstrucción, completitud e identidad analítica:
  como máximo \(10^{-10}\);
- error VJP máximo: como máximo \(10^{-9}\);
- igualdad tensor a tensor del estado tras el round-trip;
- cero cambios de decisión fuera de un margen de \(2\times10^{-10}\);
- backend `exact_relu_kan` en todas las ejecuciones.

H1 solo pasa si lo hace el 100 % de las redes. Una media pequeña no puede
ocultar un caso incompatible. Estas pruebas finitas validan la implementación;
la igualdad global en aritmética real procede de la construcción algebraica,
no del muestreo de 9.045 filas.

## H2: asociación por uso

Para el proxy sintético se registran por separado:

- asociación con `sex_Male`;
- cambio medio de probabilidad al sustituir \(Z\) por el baseline;
- tasa de decisiones que cambian;
- intervención normalizada;
- score compuesto;
- rango entre entradas no protegidas;
- cambio de margen calculado por el oráculo.

Las columnas protegidas directas seguirán apareciendo en el informe, pero se
excluyen del ranking de proxies no protegidos usado en esta hipótesis. No tiene
sentido pedir que una copia indirecta supere a la propia variable protegida.

Los controles exigen que:

- el nivel independiente tenga \(\eta\leq0{,}02\);
- el nivel asociado tenga \(\eta\geq0{,}85\);
- con dosis cero, la intervención y el score del proxy sean nulos;
- con uso pero sin asociación, exista influencia y el score permanezca como
  máximo en `0.02`;
- con asociación y uso, la influencia directa normalizada sea al menos `0.25`
  y el proxy aparezca entre los tres primeros.

Las puertas empíricas deben cumplirse en al menos cuatro de cinco semillas.
Las identidades analíticas y los efectos nulos por dosis cero deben cumplirse
en las cinco. El score normalizado no se comparará entre condiciones: su
denominador cambia con el modelo. H2 contrasta sus dos componentes y el ranking
dentro de cada ejecución, evitando una comparación que el propio score no
permite.

## H3: dosis–respuesta

Para cada una de las diez series asociación–semilla se ordenarán las cinco
dosis sin reordenar ni seleccionar filas. El cambio medio de probabilidad y la
tasa de decisiones modificadas no deben disminuir al aumentar \(d\). La
correlación de Spearman entre dosis y cambio medio de probabilidad debe ser al
menos `0.999999`.

La magnitud del margen obtenida por el oráculo debe ser exactamente la dosis,
con error máximo \(10^{-10}\). La monotonicidad empírica debe pasar en al menos
nueve de las diez series. Las diferencias de selección entre grupos también
se representarán por dosis, pero no se exige que sean monótonas: la red pública
ya contiene dependencias reales y los umbrales discretos pueden producir una
respuesta más compleja.

## H4: reproducción de disparidades

Un cálculo independiente, que no importará funciones de
`exact_kan.fairness`, reconstruirá las predicciones mediante

```text
softmax(logits)[:, 1] >= 0.5
```

y volverá a calcular recuentos, prevalencia, selección, accuracy, TPR, FNR,
FPR, TNR, PPV, NPV, Brier, brechas máximo–mínimo y ratios mínimo/máximo.

Los recuentos deben coincidir exactamente. Toda tasa y brecha finita debe
coincidir con error máximo \(10^{-12}\), y el patrón de métricas indefinidas
debe ser idéntico. Esta es una prueba de corrección de cálculo, no una prueba
de que una métrica concreta sea la definición adecuada de equidad.

Los intervalos Wilson y las 250 réplicas bootstrap se incluyen para comprobar
que el informe funciona y es reproducible. Con cinco semillas sintéticas y un
solo dataset no se afirmará cobertura, potencia ni control del error de tipo I.

## H5: coste

El núcleo de cada auditoría se ejecutará en CPU y `float64`, con un hilo de
PyTorch, 12 explicaciones locales, 512 filas de validación, 4.096 para el
resumen global, las 9.045 filas completas para proxies y un límite de 100.000
intervalos por camino. Usar todo el test en el cribado evita que una submuestra
aleatoria rompa artificialmente el control estratificado con \(q=0{,}50\).

Los casos locales se fijan sin consultar etiquetas, predicciones ni errores:

\[
I=\left\lfloor\operatorname{linspace}(0,9044,12)\right\rfloor
=\{0,822,1644,2466,3288,4110,4933,5755,6577,7399,8221,9044\}.
\]

En la máquina que quede registrada en el manifiesto se exige:

- mediana de tiempo exterior no superior a 30 segundos;
- percentil 95 no superior a 120 segundos;
- memoria residente máxima no superior a 4 GiB;
- cero desbordamientos del enumerador y cero ejecuciones fallidas.

Descarga y verificación de activos quedan fuera del tiempo del núcleo, pero el
tiempo de carga se informa por separado. Los umbrales no se extrapolan a otra
máquina sin repetir y documentar el entorno.

## Regla de decisión y resultados que se conservarán

El resultado global será `PILOT_PASS` solo si H1, H2, H3, H4 y H5 superan sus
puertas agregadas. Una ejecución ausente o fallida cuenta como fallo, no se
elimina. No se usarán p-valores confirmatorios; se publicarán los 50 registros,
medianas, mínimos, máximos y curvas emparejadas.

El paquete de resultados deberá contener manifiesto del entorno, verificación
de fuentes, un registro JSON por ejecución, resumen, puertas, informe HTML,
cinco figuras y checksums. Esto permite revisar un fallo sin depender de una
figura o conclusión narrativa.

## Qué quedará para el estudio confirmatorio

Si el piloto funciona, el siguiente protocolo será nuevo y se sellará antes de
abrir sus datos de evaluación. Incluirá como mínimo:

- 30 repeticiones independientes por condición primaria;
- ACSIncome u otro test externo no consumido durante el desarrollo;
- cálculo prospectivo de potencia y soporte mínimo por intersección;
- estimación de cobertura y error de tipo I;
- proxies múltiples e interseccionales;
- estabilidad entre semillas de entrenamiento, muestras y baselines.

El resultado de este piloto, positivo o negativo, no sustituye esa fase.

## Resultado de v0.1 y enmienda post hoc v0.2

La matriz v0.1 se ejecutó completa el 18 de agosto de 2026. Su decisión se
conserva como **`PILOT_FAIL`**. Pasaron H1 (fidelidad exacta), H3
(dosis–respuesta), H4 (reproducción independiente de disparidades) y H5
(coste). H2 falló una única puerta: la intervención directa normalizada del
control asociado y usado debía alcanzar `0.25`, pero quedó aproximadamente
entre `0.2135` y `0.2151` en las cinco semillas.

Ese valor se define dividiendo el cambio de probabilidad del proxy por el
mayor cambio de cualquier entrada dentro de la misma ejecución. Por ello
depende de las otras variables y no permite comparar intensidades funcionales
entre modelos. El fallo no se elimina ni se reclasifica: reveló que esa puerta
era una medida inadecuada para el oráculo planteado.

La enmienda
[`auditor_scientific_validation_pilot_v0.2.json`](../benchmark/protocols/auditor_scientific_validation_pilot_v0.2.json)
es explícitamente **post hoc y exploratoria**. Conserva el factorial, las
semillas y todas las puertas restantes, pero sustituye esa única magnitud por
el cambio absoluto del escalar explicado. Para clasificación binaria, el
escalar es el margen `logit[1]−logit[0]`. En el control de dosis uno, la
intervención `Z→0.5` tiene un efecto oráculo exactamente igual a uno en cada
fila. Esta comprobación es absoluta, interpretable y comparable, aunque su
resultado seguirá sin ser confirmatorio porque los datos ya fueron observados.
