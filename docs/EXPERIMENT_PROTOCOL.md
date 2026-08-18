# Protocolo experimental de ExactKAN ExplainBench v0.2

## Estado y regla de preregistro

Este documento define el protocolo candidato para la versión `0.2.0`. Está
basado en el código público de ExactKAN ExplainBench en el commit
`4b08578d63ff123f1692a9c84247471e1cfa9880` y en el dataset `v0.1.0`
([DOI de versión](https://doi.org/10.5281/zenodo.21533619)). La versión 0.1
es evidencia de viabilidad; no se reutilizará como resultado confirmatorio de
la v0.2.

El protocolo se considerará preregistrado cuando:

1. este archivo, la configuración legible por máquina y el código de análisis
   estén en un commit y una etiqueta inmutables;
2. sus SHA-256 y la fecha UTC se depositen en un registro con sello temporal;
3. las fuentes, modelos, particiones, semillas, baselines, salidas objetivo y
   umbrales descritos aquí estén congelados;
4. no se hayan calculado métricas sobre los conjuntos de evaluación de v0.2.

Después de ese momento, cualquier cambio exigirá un apéndice fechado que
conserve el protocolo anterior. Los resultados afectados se etiquetarán como
`exploratory` y no como `confirmatory`. Un fallo de una hipótesis o de una
puerta de fidelidad se publicará; no se modificará el umbral tras observarlo.

## Objetivo científico

La conversión explícita entre KAN lineales a trozos y redes ReLU ya existe en
la literatura. El objetivo de este proyecto no es presentar esa existencia
como novedosa, sino estudiar si una conversión exacta:

- proporciona una implementación auditable para explicar redes preentrenadas;
- separa los fallos de una explicación de los errores de aproximación;
- permite detectar explicaciones dependientes de la parametrización;
- permite canonizar o señalar esa dependencia sin modificar la función;
- produce certificados locales cuya validez pueda comprobarse.

La unidad funcional que se explica será siempre una salida escalar \(g(x)\).
En clasificación binaria se usará el margen entre logits

\[
g(x)=z_1(x)-z_0(x),
\]

manteniendo `softmax` fuera de la red convertida. En T5 se explicará cada canal
de salida seleccionado por separado.

## Preguntas de investigación

| ID | Pregunta |
| --- | --- |
| RQ1 | ¿Conserva el compilador la función, la estructura canónica y las derivadas pertinentes de redes ReLU públicas ya entrenadas? |
| RQ2 | ¿Qué explicaciones permanecen invariantes cuando cambia la parametrización pero no cambia la función? |
| RQ3 | ¿Las explicaciones KAN recuperan señal relevante conocida o fidelidad predictiva sin atribuir al cambio de representación una ventaja inexistente? |
| RQ4 | ¿Un certificado de región afín predice correctamente el dominio de validez local y la estabilidad de la explicación? |
| RQ5 | ¿Se mantienen las garantías numéricas al pasar de modelos tabulares a un bloque ReLU de un Transformer público? |

## Hipótesis y criterios de decisión

### H1. Fidelidad de la conversión

**H1a, estructural.** Para toda MLP compatible, la composición canónica
`KAN→MLP` aplicada a `MLP→KAN` recuperará arquitectura, nombres, formas, pesos y
sesgos tensor a tensor. Se exige igualdad exacta con `torch.equal` en el 100 %
de los modelos compatibles.

**H1b, funcional y numérica.** La MLP, la KAN y el round-trip pasarán las
puertas de error de la sección «Umbrales preregistrados» en todas las entradas
de evaluación. La prueba finita será un diagnóstico numérico; la igualdad
global procederá de la demostración matemática para la clase soportada.

**H1c, diferencial.** Los Jacobianos seleccionados serán iguales fuera de los
puntos de quiebro, dentro de la tolerancia preregistrada. Los puntos de
quiebro se conservarán y reportarán, pero no se usarán para afirmar igualdad
entre las convenciones de subgradiente de implementaciones diferentes.

### H2. Invariancia y dependencia de la parametrización

**H2a.** Integrated Gradients (IG) exactos, calculados sobre el mismo escalar,
baseline y camino, serán invariantes entre implementaciones funcionalmente
equivalentes dentro de la tolerancia. Esta hipótesis es un control positivo de
`Implementation Invariance`, no una hipótesis de superioridad de KAN.

**H2b.** Al menos una familia metamórfica conservará la salida y, a la vez,
alterará materialmente una explicación interna no canonizada. La evidencia
confirmatoria requerirá, para una familia declarada antes de la ejecución:

- distancia total-variation mediana entre perfiles internos de al menos
  `0.20`;
- límite inferior del IC del 95 % superior a `0.10`;
- cumplimiento simultáneo de la puerta funcional.

Se aplicará corrección de Holm sobre las cinco familias. Mostrar únicamente
que cambian los índices tras permutar neuronas no bastará: también se medirá
la distribución de masa explicativa y la complejidad del grafo sin depender
del orden de almacenamiento.

**H2c.** Una canonización se considerará eficaz únicamente si conserva la
función, reduce al menos un 50 % la distancia interna mediana respecto a la
representación sin canonizar y deja una distancia mediana no mayor que `0.05`
con límite superior del IC del 95 % no mayor que `0.10`. Si no se alcanzan
simultáneamente los tres criterios, se presentará como canonización parcial.

### H3. Señal relevante y fidelidad de la explicación

**H3a.** En Gaussian, si se puede demostrar la correspondencia fila a fila con
las máscaras y coeficientes del proceso generador, el coeficiente local
\(J_i(x)\) calculado en la KAN superará al control aleatorio en `FA@k` por al
menos `0.10`, con límite inferior del IC del 95 % mayor que cero.

**H3b.** En la misma condición, ese coeficiente local será no inferior al
coeficiente medio de camino de IG exactos en `FA@k`, con margen de no
inferioridad de `0.05`. Para esta comparación se usarán coeficientes, no el
producto con \(x-x_0\), porque la referencia del generador son sus pesos
efectivos. Esta prueba no convierte esos pesos en «explicación verdadera» de
la ANN: mide recuperación de la señal generadora, mientras que PGI/PGU y
completitud miden fidelidad al modelo.

Operacionalmente, H3b se aceptará si el límite inferior del IC del 95 % para
`FA@k(KAN local) - FA@k(IG de camino)` es mayor que `-0.05`.

Si las máscaras originales no están disponibles con identidad de fila
verificable, H3a y H3b se declararán **no evaluables**. No se reconstruirá una
verdad de referencia a partir de los propios resultados. HELOC y Adult no se
usarán para afirmar recuperación de una explicación verdadera.

### H4. Certificado de región afín

**H4a.** Para todas las perturbaciones cuya norma sea estrictamente menor que
el radio certificado, la reconstrucción afín cumplirá la puerta numérica en el
100 % de los casos.

**H4b.** El radio certificado tendrá asociación negativa con la inestabilidad
local: se preregistra como efecto material
\(\rho_\mathrm{Spearman}\leq-0.30\), con límite superior del IC del 95 % menor
que cero. Se informará por dataset, sin combinar modelos distintos en un único
p-valor.

### H5. Escalabilidad a T5

El bloque T5 completo superará las puertas de salida sobre todos los tokens no
especiales del corpus de evaluación, no solo sobre una submuestra. Los ocho
Jacobianos de salida seleccionados se verificarán para todos esos tokens y el
Jacobiano \(256\times256\) se verificará en el subconjunto fijo descrito más
abajo. Tiempo y memoria serán resultados descriptivos: no se preregistra una
afirmación de mayor eficiencia.

## Afirmaciones que no se harán

Aunque los resultados sean positivos, este estudio no afirmará que:

- toda KAN sea equivalente a toda red neuronal o viceversa;
- se admitan fuera de lo probado convoluciones, atención, normalización,
  residuales, GELU/SiLU, cuantización o módulos PyTorch arbitrarios;
- la conversión sea bit a bit exacta en coma flotante;
- `autograd` deba escoger el mismo subgradiente exactamente en un quiebro
  ReLU;
- una KAN convertida sea automáticamente más simple, sparse, semántica,
  causal, justa o comprensible para humanos;
- las aristas, neuronas o canales ocultos tengan significado humano por sí
  mismos;
- los coeficientes del proceso generador de Gaussian sean la explicación
  funcional verdadera de una ANN imperfectamente aprendida;
- perturbación, ablación, PGI o PGU identifiquen efectos causales;
- los canales ocultos de T5 correspondan a conceptos lingüísticos;
- el bloque `DenseReluDense` represente la conversión del Transformer entero;
- los resultados de tres datasets tabulares y un checkpoint generalicen a
  todas las arquitecturas, tareas o poblaciones;
- la evaluación de una red preentrenada valide la calidad, seguridad o
  equidad de sus predicciones;
- una equivalencia observada en muestras constituya por sí sola una prueba
  global.

## Objetos matemáticos y errores

Sea \(f_\theta\) una MLP ReLU compatible, \(C(f_\theta)\) su KAN canónica y
\(R(C(f_\theta))\) el round-trip. Para una transformación metamórfica \(T_s\),
la construcción deberá demostrar algebraicamente

\[
f_\theta(x)=f_{T_s(\theta)}(x)
\]

en aritmética real.

Para comparar tensores se usará el error normalizado

\[
E_\infty(a,b)=
\frac{\lVert a-b\rVert_\infty}
{\max(1,\lVert a\rVert_\infty,\lVert b\rVert_\infty)}.
\]

Se guardarán además error absoluto máximo, error relativo elemento a elemento,
RMSE y cuantiles `0.50`, `0.95`, `0.99` y `1.00`. El criterio de aceptación
solo dependerá de \(E_\infty\), porque el error relativo ordinario es inestable
cerca de cero.

Para atribuciones \(A(x)\), la completitud se medirá mediante

\[
E_\mathrm{comp}=
\max_x
\frac{
\left|\sum_i A_i(x)-[g(x)-g(x_0)]\right|
}{
\max(1,|g(x)-g(x_0)|)
}.
\]

La igualdad local se comprobará mediante

\[
g(x)=r_x+\sum_i J_i(x)(x_i-x_{0i}).
\]

El certificado de una región ReLU usará, dentro del patrón activo de \(x\),
la expresión afín de cada preactivación
\(z_{\ell j}(y)=a_{\ell j}^{\mathsf T}y+c_{\ell j}\). Su radio euclídeo será

\[
\rho(x)=
\min_{\ell,j:\lVert a_{\ell j}\rVert_2>0}
\frac{|z_{\ell j}(x)|}{\lVert a_{\ell j}\rVert_2}.
\]

Las restricciones constantes se tratarán explícitamente; una restricción
incompatible invalidará el certificado y una red globalmente afín podrá tener
radio infinito.

## Datasets y modelos preentrenados

### Orden y alcance

| Orden | Fuente | Modelo previsto | Función en el estudio |
| ---: | --- | --- | --- |
| 1 | OpenXAI Gaussian | ANN ReLU `20→100→100→2` | Piloto tabular con señal generadora potencialmente verificable |
| 2 | OpenXAI HELOC | ANN ReLU `23→100→100→2` | Variables humanas; fidelidad y estabilidad, no verdad causal |
| 3 | OpenXAI Adult | ANN ReLU `d→100→100→2`, con `d` verificado desde el checkpoint | Variables humanas mixtas; fidelidad y estabilidad |
| 4 | `google/t5-efficient-tiny` | Bloque `256→1024→256` | Escalabilidad y explicación en espacio oculto |

El código OpenXAI inspeccionado para diseñar este protocolo corresponde al
commit candidato
`a18288620464250856b55234266a6d1dabb64656`. Su clase
`ArtificialNeuralNetwork` construye dos capas ocultas ReLU de 100 unidades y
una salida de dos logits. Antes de ejecutar, ese commit y cada artefacto de
Harvard Dataverse se fijarán en el manifiesto final.

Los identificadores que usa ese snapshot son:

| Dataset | Train | Test | ANN preentrenada |
| --- | ---: | ---: | ---: |
| Gaussian | `8550929` | `8550941` | `8550957` |
| HELOC | `8550942` | `8550943` | `8550952` |
| Adult | `8550940` | `8550933` | `8550958` |

Estos números son identificadores de archivo, no sustituyen al DOI, la versión,
la licencia ni el checksum. El adaptador recuperará la metadata de Dataverse,
guardará el identificador persistente y la versión del dataset, descargará por
HTTPS y verificará SHA-256 antes de cargar. Un `state_dict` de PyTorch se
abrirá con `weights_only=True`; no se ejecutará código serializado remoto.

Para OpenXAI se extraerá `model.network`, es decir, los logits antes de
`softmax`. El número de entradas y todas las formas se inferirán y validarán
contra el `state_dict`; una discrepancia con la tabla detendrá el experimento.
No se reentrenará ni ajustará el modelo con datos de evaluación.

### Particularidades de Gaussian

La implementación pública del generador usa 20 variables continuas y puede
producir máscaras y pesos efectivos dependientes del clúster. Esos valores son
verdad del proceso generador, no necesariamente de la función aprendida por la
ANN. Solo se usarán en H3 si:

1. proceden de la misma ejecución/versionado que los CSV y el checkpoint;
2. cada fila conserva un identificador o hash que permite alineación exacta;
3. la verificación no requiere inferir máscaras usando predicciones o
   explicaciones del modelo;
4. la licencia permite su tratamiento y publicación derivada.

### Particularidades de T5

Se mantendrá la fuente ya fijada en v0.1:

- repositorio: `google/t5-efficient-tiny`;
- revisión:
  `3441d7e8bf3f89841f366d39452b95200416e4a9`;
- módulo: `encoder.block.0.layer.1.DenseReluDense`;
- arquitectura en evaluación: `Linear(bias=False)–ReLU–Linear(bias=False)`;
- anchuras: `256→1024→256`;
- licencia upstream declarada: Apache-2.0.

`LayerNorm`, residual, dropout externo, atención y el resto del Transformer
quedan fuera. El dropout interno deberá estar desactivado mediante `eval()`.

## Particiones y prevención de leakage

### Tabular

Se conservarán las particiones train/test publicadas por OpenXAI. No se
repartirá de nuevo el conjunto completo.

1. **Train upstream:** única fuente para ajustar el preprocesado.
2. **Calibración:** filas de train cuyo
   `int(SHA256(dataset_id || row_index || canonical_feature_bytes), 16) mod 5 == 0`.
   Se usará para baseline, parámetros de canonización y comprobaciones de
   integración.
3. **Desarrollo:** las demás filas de train. Se usará solo para depuración y
   pruebas que no determinen resultados.
4. **Evaluación:** test upstream intacto. No se usará para elegir método,
   baseline, hiperparámetros, umbrales, perturbaciones ni canonización.

`canonical_feature_bytes` excluye expresamente la etiqueta y cualquier
predicción. La selección de filas para explicaciones, certificados o
metamorfismos no puede depender del target de evaluación.

OpenXAI ajusta actualmente un `MinMaxScaler` independiente al construir cada
split. Esa práctica usa la distribución de test y además cambia el sistema de
coordenadas entre train y test. El análisis primario ajustará el escalador una
sola vez sobre train upstream y lo aplicará sin `fit` a calibración,
desarrollo y evaluación. Como análisis de reproducción, se podrá ejecutar el
preprocesado upstream por separado, claramente marcado como secundario y con
leakage; nunca se usará para escoger el análisis primario.

El baseline tabular primario será la media por característica de calibración
en el espacio escalado. Se conservarán como análisis de sensibilidad,
predeclarados pero no confirmatorios, el vector cero y el medoide más próximo
a esa media. En Adult, un camino que atraviese valores fraccionarios de
variables discretas se interpretará como una trayectoria matemática, no como
una intervención válida.

La conversión, los errores de salida y las explicaciones deterministas se
calcularán sobre todo test cuando sea viable. Para Gaussian:

- fidelidad de salida: todo test;
- explicaciones exactas, certificados y metamorfismos: una submuestra fija de
  `min(10000, n_test)` filas ordenadas por el hash anterior;
- LIME, SHAP y estabilidad costosa: las primeras
  `min(1000, n_subsample)` filas de ese orden hash.

Para HELOC y Adult se usará todo test salvo que supere 10 000 filas, en cuyo
caso se aplicará la misma regla. Las comparaciones emparejadas usarán siempre
la intersección predefinida, no subconjuntos distintos por método.

### T5

Los 32 textos de `benchmark/corpora/calibration_v1.jsonl` y sus 427 tokens no
especiales pertenecen exclusivamente a calibración en v0.2. Fijarán:

- la media de cada canal de entrada usada como baseline;
- los ocho canales objetivo con mayor activación absoluta media;
- tamaños de lote y comprobaciones de memoria.

Antes del preregistro se creará `evaluation_v1.jsonl` con 32 textos nuevos,
cuatro en cada uno de los ocho dominios de calibración. Tendrá al menos 400
tokens no especiales con `max_length=96`. No podrá compartir texto
normalizado ni hash de oración con calibración. Si no alcanza 400 tokens,
podrá ampliarse **antes** de congelar el protocolo; después no se modificará.

Todos los tokens no especiales de evaluación se analizarán. Para controlar la
dependencia entre tokens, la unidad de remuestreo estadístico será el texto.
Los Jacobianos completos se calcularán para 32 tokens elegidos antes de
ejecutar por el menor hash de
`text_id || token_position || token_id`; no se elegirán por activación o error.

### Controles automáticos contra leakage

Cada ejecución deberá registrar el rol de cada fila/texto y rechazará:

- solapamiento de hashes entre calibración y evaluación;
- ajuste de un transformador con filas de evaluación;
- selección de salidas o baseline después de abrir resultados de evaluación;
- uso de etiquetas de evaluación en una explicación;
- cambios de orden o tamaño muestral no reflejados en el manifiesto.

## Métodos y baselines

Todos los métodos explicarán el mismo \(g\), con el mismo baseline y en las
mismas entradas. Las atribuciones se conservarán con signo y también se
ordenarán por valor absoluto cuando una métrica requiera ranking.

| Método | Implementación/propósito |
| --- | --- |
| KAN local afín | Coeficientes, contribuciones centradas, residual y radio certificado |
| KAN IG exactos | Integral exacta por todos los intervalos afines del segmento |
| MLP IG exactos | Mismos intervalos y camino; control de invariancia |
| IG numéricos | Gauss-Legendre con 512 puntos; 128 y 256 solo para diagnóstico de convergencia |
| Gradiente | Jacobiano local del margen/canal seleccionado |
| Gradiente × delta | \(J(x)\odot(x-x_0)\) |
| KAN aristas sin canonizar | Perfil interno cuya dependencia de parametrización se somete a prueba |
| KAN canonizada | Mismo perfil después de ordenar, normalizar, fusionar o eliminar equivalencias demostradas |
| LIME | 1000 muestras, `kernel_width=0.75`, `std=0.1`, sin discretización |
| Kernel SHAP | 500 muestras con background de calibración fijado |
| SmoothGrad | 100 muestras, desviación estándar `0.1` en el espacio escalado |
| Control aleatorio | Ranking y signos pseudoaleatorios con semillas fijadas |

El método KAN confirmatorio de H3 será el vector firmado de coeficientes
locales \(J_i(x)\) que ya fundamenta `local_affine_explanation`. El comparador
de camino será el gradiente medio integrado antes de multiplicarlo por
\(x-x_0\). Las contribuciones centradas, los IG completos y la masa de aristas
se conservarán para completitud, fidelidad e invariancia, pero no se mezclarán
con la referencia de coeficientes del generador.

La implementación candidata ya restringe redes
`Linear–ReLU–…–Linear` profundas al segmento completo, enumera todos sus
intervalos afines e integra el Jacobiano constante de cada uno. Conserva por
entrada los quiebros, multiplicidades, complejidad de la partición y tramos
contenidos en una frontera. El modo confirmatorio rechazará estos últimos
porque el gradiente ambiental no es único sobre un conjunto de medida
positiva. La cuadratura Gauss–Legendre seguirá siendo únicamente un contraste
numérico independiente, nunca el resultado denominado IG «exacto».

La implementación profunda supera casos construidos con cruces múltiples y
coincidentes, la fórmula cerrada independiente de una capa oculta,
completitud contra `forward`, reversión del camino y comparación MLP–KAN.
Esto elimina el bloqueo de ingeniería, pero la ejecución confirmatoria
continúa pendiente de congelar y preregistrar código, manifiestos y protocolo.

Los hiperparámetros anteriores replican, donde es aplicable, la configuración
pública de OpenXAI. Cualquier incompatibilidad de versión se resolverá en
calibración y se documentará antes de preregistrar. Un método que devuelva
valores no finitos o falle no será sustituido silenciosamente.

## Controles metamórficos

Se generarán 20 variantes por familia y modelo con flujos derivados de la
semilla maestra `20260724`. Cada transformación se aplicará de forma
independiente a todas las capas ocultas compatibles y almacenará un mapa de
linaje entre unidades originales y transformadas.

1. **Permutación (`P`).** Permutar filas y sesgos de una capa oculta y aplicar
   la permutación inversa a las columnas de la capa siguiente.
2. **Reescalado positivo (`S`).** Para cada unidad, muestrear
   \(\log c\sim U[-\log4,\log4]\), multiplicar sus pesos entrantes y sesgo por
   \(c>0\), y dividir sus pesos salientes por \(c\).
3. **Duplicación (`D`).** Duplicar el 10 % de las unidades, redondeando hacia
   arriba, y repartir sus pesos salientes entre original y copia con
   \(r\sim U[0.25,0.75]\).
4. **Unidades muertas (`Z`).** Añadir copias del 10 % de las unidades con
   pesos salientes exactamente cero.
5. **Caminos cancelados (`C`).** Para el 5 % de las unidades, añadir dos copias
   idénticas con vectores salientes \(v\) y \(-v\).

Las composiciones de varias familias serán exploratorias en v0.2. Cada variante
se someterá primero a las puertas funcionales. Una variante que falle seguirá
en el informe como fallo de estabilidad numérica, pero no se mezclará con el
análisis de explicaciones de funciones aceptadas.

Para no confundir permutar etiquetas con cambiar contenido, se medirán tres
niveles:

- atribución a características de entrada, con dimensión común;
- perfil de masa interna por capa;
- grafo alineado mediante el mapa de linaje y grafo canonizado.

Para una entrada \(x\), el perfil bruto de una arista será

\[
q^{raw}_{\ell ji}(x)
=\phi_{\ell ji}(h_{\ell-1,i}(x)),
\]

incluyendo cada sesgo como una entrada constante del nodo. Cada capa se
normalizará por separado:

\[
p_{\ell e}(x)
=\frac{|q_{\ell e}(x)|}
{\sum_{e'}|q_{\ell e'}(x)|}.
\]

La distancia interna primaria por entrada será la media entre capas de

\[
\operatorname{TV}_\ell(x)
=\frac12\lVert p_\ell(x)-p'_\ell(x)\rVert_1.
\]

No se mezclarán en una única normalización capas con distinta escala y número
de aristas. Una capa sin masa se declarará no evaluable. Se guardará además el
perfil ponderado por el adjunto de salida,

\[
q^{out}_{\ell ji}(x)
=\frac{\partial g}{\partial h_{\ell j}}
q^{raw}_{\ell ji}(x),
\]

como control funcional de reescalado. Los perfiles se calcularán por fila
antes de agregar o remuestrear; no se normalizará después de promediar las
filas. También se guardarán entropía normalizada, Gini, número de entradas
necesario para acumular el 90 % de la masa, distancia coseno, correlación de
Spearman y Jaccard top-\(k\).

## Métricas

### Equivalencia y completitud

- error \(E_\infty\) de salida MLP–KAN, MLP–round-trip y KAN–round-trip;
- error del margen y concordancia de clase;
- igualdad exacta de `state_dict` en round-trip canónico;
- Jacobiano completo en tabular;
- ocho filas de Jacobiano en todos los tokens T5;
- Jacobiano completo en los 32 tokens T5 fijados;
- 32 VJP adicionales por token T5, con sondas Rademacher fijadas;
- error de reconstrucción afín;
- error de completitud de IG;
- número de quiebros cruzados y entradas situadas en un quiebro.

### Fidelidad y señal relevante

- accuracy, balanced accuracy, F1 y AUROC del checkpoint, como caracterización
  descriptiva y comprobación del adaptador, no como criterio para escogerlo;
- `FA@k`, `RA@k`, `SA@k`, `SRA@k`, PRA y correlación de Spearman cuando
  exista referencia válida;
- PGI y PGU con 100 perturbaciones por entrada y semilla fijada;
- curva de eliminación/inserción y área bajo la curva;
- diferencia entre la salida explicada y la reconstruida;
- tasa de fallos y valores no finitos por método.

Se fija \(k=\lceil0.25d\rceil\), siguiendo la fracción usada por OpenXAI. Los
empates se resolverán de forma estable por índice de característica después
de ordenar por magnitud. PGI/PGU y las curvas de perturbación miden asociación
con el comportamiento del modelo bajo ese operador; no causalidad.

### Invariancia, estabilidad y certificado

- \(E_\infty\) entre atribuciones de implementaciones equivalentes;
- Jaccard top-\(k\), concordancia de signo, Spearman y coseno;
- distancia total-variation de masa interna antes y después de canonizar;
- RIS y cambio de ranking bajo perturbaciones;
- radio \(\rho(x)\) y correlación con inestabilidad;
- reconstrucción a radios
  `0.25ρ`, `0.50ρ`, `0.90ρ`, `1.10ρ` y `2.00ρ`, con 32 direcciones
  pseudoaleatorias fijadas por entrada.

Que una perturbación exterior a \(\rho\) no cruce una frontera no invalida el
certificado. En cambio, un solo fallo interior por encima de la tolerancia
invalida H4a.

### Coste

- tiempo de conversión, canonización y explicación;
- tiempo por muestra;
- pico de RAM;
- número de parámetros, aristas, bisagras y regiones atravesadas;
- factor de crecimiento del round-trip general;
- tamaño en disco de artefactos derivados.

Se harán cinco repeticiones de tiempo después de dos calentamientos. Se
informará mediana y rango intercuartílico; el entorno primario de fidelidad
será CPU `float64`. GPU y `float32` serán perfiles secundarios.

## Umbrales preregistrados

| Control | Umbral confirmatorio |
| --- | ---: |
| Salida, margen y reconstrucción local en CPU `float64` | \(E_\infty\leq10^{-10}\) |
| Jacobiano/VJP fuera de quiebros en CPU `float64` | \(E_\infty\leq10^{-9}\) |
| IG MLP–KAN en CPU `float64` | \(E_\infty\leq10^{-9}\) |
| Completitud de IG en CPU `float64` | \(E_\mathrm{comp}\leq10^{-10}\) |
| Bloque T5 original–MLP extraída en `float32` | \(E_\infty\leq10^{-6}\) |
| MLP–KAN en `float32` | \(E_\infty\leq10^{-5}\) |
| Round-trip canónico | 100 % de tensores iguales con `torch.equal` |
| Concordancia de clase | 100 %, aplicando la política de empate |
| Valores finitos en métodos confirmatorios | 100 % |
| Reconstrucciones estrictamente dentro de \(\rho\) | 100 % bajo tolerancia |

En clasificación se declarará `tie` si ambos márgenes tienen magnitud no mayor
que `1e-12` en `float64` o `1e-6` en `float32`; dos empates cuentan como
concordantes. Se publicará el número de casos afectados.

Un punto se marcará como numéricamente próximo a un quiebro cuando

\[
|z_{\ell j}(x)|\leq
64\,\epsilon_\mathrm{dtype}
\max(1,\lVert z_\ell(x)\rVert_\infty).
\]

La fórmula implementada debe usar el producto
`64 * eps * max(1, norm)`; la expresión anterior se entiende con esa
multiplicación. Esos puntos se incluyen en salida y completitud, pero se
separan en las métricas de derivada.

Los umbrales son puertas conjuntas, no promedios: no se compensará un fallo
grande con muchos casos fáciles. Se conservará la distribución completa del
error.

## Plan estadístico

Las pruebas de equivalencia estructural y numérica son deterministas y se
decidirán mediante las puertas anteriores, sin p-valores.

Para comparaciones de explicaciones:

- se usarán diferencias emparejadas por entrada;
- se informará mediana, media recortada al 10 %, diferencia absoluta y
  diferencia relativa cuando esté definida;
- los IC del 95 % usarán 10 000 réplicas bootstrap con semillas derivadas de
  la semilla maestra;
- Gaussian se remuestreará por clúster si el identificador original está
  disponible; en caso contrario, por fila y con esa limitación explícita;
- HELOC y Adult se remuestrearán por fila;
- T5 se remuestreará por texto, nunca por token independiente;
- en metamorfismos se hará bootstrap jerárquico por semilla de transformación
  y después por unidad de evaluación;
- las pruebas emparejadas usarán permutación de signos con 10 000 réplicas;
- \(\alpha=0.05\), bilateral salvo las hipótesis direccionales H2c, H3 y H4;
- Holm controlará el error familiar dentro de cada RQ y dataset;
- no se agruparán datasets para fabricar una única significación.

Cada red preentrenada es un caso, no una réplica aleatoria de una población de
redes. Los IC cuantifican variación sobre entradas y transformaciones
muestreadas, no incertidumbre sobre «todas las redes neuronales».

Un método confirmatorio debe devolver resultados finitos en el 100 % de las
entradas. Los fallos se publicarán como resultado. Para comparaciones
secundarias con LIME/SHAP se informará la tasa de éxito y se usará únicamente
el conjunto emparejado común, sin imputación.

## Artefactos, procedencia y licencias

La v0.2 extenderá, sin romperlo, el esquema de `docs/DATASET_SPEC.md`:

```text
exactkan-explainbench-v0.2.0/
├── README.md
├── CITATION.cff
├── LICENSE
├── metadata.json
├── provenance.json
├── source_manifest.json
├── environment.json
├── SHA256SUMS
├── protocol/
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── analysis_plan.json
│   ├── protocol_sha256.txt
│   └── amendments.jsonl
├── inputs/
│   ├── benchmark_specs/
│   ├── calibration_manifests/
│   ├── evaluation_manifests/
│   └── split_manifest.jsonl
├── data/
│   ├── equivalence/
│   ├── explanations/
│   ├── certificates/
│   ├── metamorphic/
│   └── metrics/
├── reports/
│   ├── confirmatory.json
│   ├── exploratory.json
│   └── failures.jsonl
├── software/
└── licenses/
    ├── DATA_LICENSE.md
    └── UPSTREAM.md
```

Cada resultado deberá enlazar:

- commit y etiqueta del código;
- versión del protocolo y posibles enmiendas;
- dataset, split y hash de fila/texto;
- proveedor, URL, DOI o identificador persistente, versión y fecha de acceso;
- revisión completa y SHA-256 de cada checkpoint;
- arquitectura extraída y hash de cada tensor fuente sin redistribuirlo;
- dtype, dispositivo, biblioteca, versión y opciones deterministas;
- baseline, salida objetivo, método, parámetros y semilla;
- transformación metamórfica y mapa de linaje;
- hash de todos los artefactos de entrada y salida.

La política de licencia será conservadora:

- el código y los datos originales del proyecto continuarán bajo CC0-1.0;
- el snapshot de código OpenXAI declara MIT;
- T5 declara Apache-2.0;
- cada dataset y cada peso de OpenXAI requiere una auditoría separada;
- la licencia MIT del repositorio OpenXAI no se asumirá como licencia de
  Adult, HELOC, Gaussian ni de sus checkpoints;
- CC0 no relicenciará material de terceros;
- si una licencia no permite redistribución, el release contendrá un
  manifiesto, hashes y un script de recuperación, no los bytes;
- por defecto no se redistribuirán checkpoints ni parámetros KAN
  funcionalmente equivalentes;
- datos individuales de Adult o HELOC no se incorporarán al ZIP sin revisión
  expresa de licencia, privacidad y condiciones de la fuente.

Una fuente sin licencia clara queda excluida de la publicación, aunque pueda
usarse localmente si sus términos lo permiten. La exclusión no se sustituirá
por otra fuente después de ver resultados; requerirá una enmienda.

Según la política de versionado existente, nuevas fuentes y filas compatibles
constituyen una versión `MINOR`. Cualquier cambio de bytes publicado producirá
una nueva versión en Zenodo y un DOI de versión nuevo; el DOI conceptual podrá
seguir identificando la serie.

## Orden de ejecución

### Fase 0 — Base matemática

1. Formalizar la clase de MLP ReLU soportada y la KAN lineal a trozos.
2. Demostrar MLP→KAN, KAN→MLP, round-trip canónico y coste de la construcción.
3. Formalizar no identificabilidad por permutación, reescalado, duplicación,
   unidades muertas, caminos cancelados y reparto de constantes.
4. Demostrar el certificado de región afín y sus casos degenerados.
5. Demostrar IG exactos por restricción lineal profunda.

### Fase 1 — Ingeniería sin evaluación

1. Consolidar certificado, IG profundo, transformaciones y canonización.
2. Añadir pruebas generativas y casos construidos en `float64`.
3. Implementar el adaptador OpenXAI sin ejecutar código remoto.
4. Validar todo con redes sintéticas y con los splits de desarrollo.
5. Extender el esquema de artefactos y los validadores de checksum.

### Fase 2 — Auditoría y congelación provisional

1. Resolver DOI/versiones, licencias y hashes de OpenXAI/Dataverse.
2. Crear manifests de split sin inspeccionar métricas de test.
3. Crear y congelar el corpus T5 de evaluación.
4. Fijar entorno, dependencias, semillas, configuración y análisis.
5. Crear un candidato reproducible sin ejecutar todavía la evaluación.

### Fase 3 — Calibración

1. Calcular baselines únicamente en calibración.
2. Seleccionar los ocho canales T5 únicamente en calibración.
3. Fijar parámetros de canonización y lotes.
4. Ejecutar un ensayo completo solo sobre calibración/desarrollo.
5. Congelar el commit y la etiqueta definitivos y preregistrar sus hashes.
   Después de este punto no se ajustará nada.

### Fase 4 — Ejecución confirmatoria

1. Gaussian: fidelidad y certificado.
2. Gaussian: controles metamórficos y señal generadora, si es verificable.
3. HELOC: fidelidad, metamorfismos y estabilidad.
4. Adult: fidelidad, metamorfismos y estabilidad.
5. T5: todos los tokens, Jacobianos seleccionados y coste.

El orden es fijo. Un fallo no autoriza cambiar el pipeline para el siguiente
dataset; se corregirá únicamente mediante enmienda y la repetición se marcará
como exploratoria.

### Fase 5 — Análisis y publicación

1. Ejecutar una sola vez el script confirmatorio congelado.
2. Generar tablas y figuras directamente desde resultados con checksum.
3. Separar confirmatorio, exploratorio, fallos y datos no evaluables.
4. Repetir la reproducción offline desde un entorno limpio.
5. Revisar licencias y ausencia de pesos/datos no redistribuibles.
6. Crear el paquete de la siguiente versión, verificar `SHA256SUMS` y publicar una nueva
   versión en Zenodo.

## Condiciones para detener o degradar una afirmación

Se detendrá la ejecución confirmatoria del objeto afectado si:

- el checkpoint no coincide con su hash o no se carga como `state_dict`;
- la arquitectura incluye una operación no soportada;
- no puede reproducirse el preprocesado desde train;
- hay solapamiento entre calibración y evaluación;
- falta licencia o procedencia suficiente;
- el código exacto para redes profundas deja de superar sus pruebas;
- una métrica ha sido elegida después de observar test.

Un fallo de equivalencia no se ocultará eliminando entradas. El modelo/dataset
permanecerá en el informe con diagnóstico y las afirmaciones posteriores que
dependan de la equivalencia se declararán no evaluables.

## Referencias metodológicas

- Schoots, N., Villani, M. J. y uit de Bos, N. (2025).
  [Relating Piecewise Linear Kolmogorov Arnold Networks to ReLU Networks](https://proceedings.mlr.press/v258/schoots25a.html).
- Sundararajan, M., Taly, A. y Yan, Q. (2017).
  [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html).
- Agarwal, C. et al. (2022).
  [OpenXAI: Towards a Transparent Evaluation of Model Explanations](https://papers.nips.cc/paper/2022/hash/65398a0eba88c9b4a1c38ae405b125ef-Abstract-Datasets_and_Benchmarks.html).
- Sotoudeh, M. y Thakur, A. V. (2019).
  [Computing Linear Restrictions of Neural Networks](https://proceedings.neurips.cc/paper/2019/hash/908075ea2c025c335f4865f7db427062-Abstract.html).
- [Repositorio oficial de OpenXAI](https://github.com/AI4LIFE-GROUP/OpenXAI).
- [ExactKAN ExplainBench v0.1.0](https://doi.org/10.5281/zenodo.21533619).
