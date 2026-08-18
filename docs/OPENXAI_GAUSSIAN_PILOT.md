# Piloto exploratorio OpenXAI Gaussian

## Estado

Este documento resume el piloto ampliado con Integrated Gradients profundos,
ejecutado el 27 de julio de 2026. No es un resultado confirmatorio ni un
preregistro. Se ejecutó mientras el árbol de trabajo contenía el código nuevo
de `v0.2.1`; su finalidad es comprobar la metodología, descubrir fallos y
decidir qué debe congelarse antes del estudio confirmatorio.

El informe completo local es:

```text
artifacts/openxai-gaussian-pilot-v0.2.1/report.json
```

La ejecución resumida aquí produjo un archivo de 771.966 bytes con SHA-256:

```text
70d6ab20c2d66fe474a255bbb718b51059bd0a9b498f602b562ff7278706185f
```

`artifacts/` está excluido de Git porque contiene resultados regenerables y
la caché de fuentes externas.

## Fuente fijada

- Código: [OpenXAI, commit
  `a18288620464250856b55234266a6d1dabb64656`](https://github.com/AI4LIFE-GROUP/OpenXAI/commit/a18288620464250856b55234266a6d1dabb64656),
  licencia MIT.
- Datos y checkpoint: [Harvard Dataverse,
  DOI `10.7910/DVN/HIBCFL`](https://doi.org/10.7910/DVN/HIBCFL),
  versión 3.0, licencia CC0-1.0.
- ANN: `20 → 100 → 100 → 2`, con ReLU en las dos capas ocultas.
- Salida explicada: margen de logits \(g(u)=z_1(u)-z_0(u)\); `softmax`
  permanece fuera de la red convertida.

El adaptador verifica tamaño y SHA-256 de cada byte stream antes de abrir el
checkpoint con `torch.load(..., weights_only=True)`. También valida claves,
formas, dtype, finitud y los 12.402 parámetros esperados.

## Preprocesado y limitación del checkpoint

OpenXAI ajusta un `MinMaxScaler` independiente para train y test. Además,
consultó test durante las épocas de entrenamiento para conservar el mejor
checkpoint. El piloto separa explícitamente:

- análisis primario: scaler ajustado solo con train y aplicado a test;
- reproducción histórica con leakage: scaler reajustado con el propio test.

El primer modo obtuvo `accuracy = 0,9136`; la reproducción upstream obtuvo
`0,9032`, que coincide con el 90,32 % codificado en el nombre original del
checkpoint. Corregir el scaler no convierte el test en un holdout
independiente: la selección previa del checkpoint no puede deshacerse.

El baseline procede únicamente del subconjunto de calibración de train,
seleccionado mediante una regla SHA-256 determinista. No se usan estadísticas
de test para construirlo.

## Equivalencia ANN ↔ KAN

Todas las 1.250 filas de test pasaron las puertas numéricas.

| Comparación | Máximo absoluto | \(E_\infty\) |
| --- | ---: | ---: |
| Logits MLP–KAN, `float64` | \(1,066\times10^{-14}\) | \(4,172\times10^{-16}\) |
| Margen MLP–KAN, `float64` | \(1,066\times10^{-14}\) | \(2,102\times10^{-16}\) |
| Jacobiano del margen MLP–KAN | \(8,527\times10^{-14}\) | \(6,111\times10^{-16}\) |
| Logits MLP–KAN, `float32` | \(3,815\times10^{-6}\) | \(1,493\times10^{-7}\) |
| MLP–round-trip | \(0\) | \(0\) |

La concordancia de clase fue del 100 %, no hubo márgenes dentro de
\(10^{-12}\) de cero y el round-trip recuperó todos los tensores con
`torch.equal`.

Estas pruebas cuantifican la implementación en coma flotante. La igualdad
global no se deduce de las 1.250 filas: procede de la construcción algebraica
demostrada en [`THEORY.md`](THEORY.md).

## Integrated Gradients profundos exactos

Se implementó una restricción lineal capa a capa siguiendo el precedente
`ExactLine`: para cada camino
\(x(t)=x_0+t(x-x_0)\) se enumeran todos los intervalos donde la red completa
es afín, y se suma el Jacobiano constante de cada intervalo multiplicado por
su longitud. No se usa cuadratura para producir el resultado exacto.

Se ejecutó el mismo algoritmo, de forma independiente, sobre la MLP original
y la KAN canónica:

| Comprobación | Resultado |
| --- | ---: |
| Error máximo IG MLP–KAN | \(0\) |
| Error máximo del coeficiente medio de camino MLP–KAN | \(0\) |
| Diferencia máxima entre quiebros MLP–KAN | \(0\) |
| Error máximo de completitud MLP | \(2,132\times10^{-14}\) |
| Error máximo de completitud KAN | \(2,487\times10^{-14}\) |
| Tramos de longitud positiva sobre una frontera ReLU | \(0\) |

La completitud se contrastó contra evaluaciones `forward` independientes:
la suma de las 20 atribuciones coincide con
\(g(x)-g(x_0)\). La política estricta aborta si el camino discurre sobre una
frontera ReLU durante un intervalo de longitud positiva, porque allí el
gradiente ambiental ordinario no es único.

La red necesitó entre 18 y 97 intervalos afines por entrada, con mediana 56,
media 52,99 y percentil 95 igual a 71. La primera capa oculta añadió una
mediana de 22 quiebros; la segunda, 35. Esto confirma por qué observar
únicamente los signos inicial y final no basta en profundidad.

Como contraste independiente, se integraron con autograd los gradientes de la
MLP original mediante Gauss–Legendre de orden 512 en 128 filas seleccionadas
por hash. Su error normalizado máximo frente al resultado exacto fue
\(1,10\times10^{-3}\) para los coeficientes medios y
\(8,25\times10^{-4}\) para las atribuciones completas. Es un diagnóstico de
convergencia: los nodos fijos de la cuadratura no conocen la posición de los
quiebros y el resultado numérico no sustituye a la enumeración exacta.

## Certificados de región afín

Cada punto produjo 200 restricciones efectivas, correspondientes a las 200
preactivaciones ReLU de las capas ocultas. No se encontró ninguna fila
numéricamente próxima a un quiebro.

| Norma | Radio mediano | Media | Mínimo |
| --- | ---: | ---: | ---: |
| \(L_1\) | 0,002826 | 0,004627 | \(3,161\times10^{-6}\) |
| \(L_2\) | 0,001419 | 0,002339 | \(1,727\times10^{-6}\) |
| \(L_\infty\) | 0,000403 | 0,000653 | \(4,498\times10^{-7}\) |

Para cada entrada se probaron 32 direcciones gaussianas normalizadas. A
`0,25ρ`, `0,50ρ` y `0,90ρ`, el 100 % permaneció dentro del poliedro y el
error normalizado máximo de reconstrucción afín quedó por debajo de
\(1,3\times10^{-15}\).

Además, se usó la dirección adversaria de la restricción que alcanza el radio
\(L_2\):

- a `0,90ρ`, el 100 % permaneció dentro;
- a `1,10ρ`, el 100 % violó la restricción seleccionada;
- la reconstrucción interior tuvo \(E_\infty=9,48\times10^{-16}\).

Que muchas direcciones aleatorias a `1,10ρ` continúen dentro no contradice el
certificado: \(\rho\) es el radio del mayor balón centrado, no la distancia a
la frontera en todas las direcciones.

La asociación entre radio e inestabilidad, H4b, todavía no se evaluó. Requiere
una magnitud de perturbación absoluta fijada solo con calibración; usar una
perturbación proporcional al radio de cada caso haría circular el análisis.

## Recuperación de señal generativa

Los CSV no publican máscaras, coeficientes ni identificadores de clúster por
fila. Se reconstruyeron ejecutando de forma independiente el proceso
generador fijado y se exigió coincidencia de todas las características y
etiquetas. Por ello se denominan **señal generativa derivada y validada**, no
metadatos oficiales ni explicación verdadera de la ANN.

Como el modelo opera sobre

\[
u=(x-\min_\text{train})\oslash
(\max_\text{train}-\min_\text{train}),
\]

los coeficientes generativos se transportaron a esas coordenadas:

\[
\beta^{(u)}
=\beta^{(x)}\odot
(\max_\text{train}-\min_\text{train}).
\]

`FA@5` es la fracción de intersección entre el top‑5 del Jacobiano local y el
top‑5 de \(|\beta^{(u)}|\), con desempate estable por índice.

| Resultado | Valor |
| --- | ---: |
| `FA@5` local, macro por clúster | 0,6005 |
| `FA@5` coeficiente medio de camino, macro por clúster | 0,5819 |
| Control aleatorio, 100 rankings por fila | 0,2499 |
| Diferencia macro emparejada | 0,3507 |
| IC 95 % bootstrap jerárquico | [0,2664; 0,4388] |
| Precisión media respecto al soporte activo | 0,6845 |
| Coseno firmado medio con \(\beta^{(u)}\) | 0,6578 |

El patrón exploratorio supera el criterio candidato de diferencia mínima
0,10 y límite inferior positivo. Esto significa que el Jacobiano de la ANN
recupera parte de la estructura del generador mejor que el azar; no significa
que los pesos del generador sean la explicación funcional verdadera de una
ANN con error predictivo.

Para H3b, la diferencia macro
`FA@5(local) − FA@5(coeficiente medio de camino)` fue 0,0186, con IC 95 %
bootstrap jerárquico \([-0,0327; 0,0649]\). El límite inferior es mayor que
el margen preregistrado de no inferioridad \(-0,05\), por lo que el patrón
exploratorio de no inferioridad se cumple. No implica superioridad del método
local: el intervalo incluye cero y este piloto no es confirmatorio.

## Controles metamórficos

Se generaron 20 variantes de cada familia con factores y permutaciones
fijados por semilla.

### Permutación

Sin alinear, la TV del perfil bruto cambia porque se han renombrado unidades.
Después de aplicar el mapa de linaje:

- TV alineada mediana del perfil bruto:
  \(7,22\times10^{-17}\);
- TV mediana del perfil ponderado por la salida:
  \(4,48\times10^{-17}\);
- todas las puertas funcionales y de Jacobiano pasaron.

Por tanto, la permutación funciona como control negativo: la diferencia no
debe interpretarse sin alinear neuronas.

### Reescalado positivo

El reescalado conserva la función mediante la homogeneidad positiva de ReLU,
pero altera las magnitudes internas brutas:

- TV bruta mediana por capa: `0,2081`;
- IC bootstrap del 95 % para la mediana: `[0,2037; 0,2141]`;
- TV mediana ponderada por el adjunto de salida:
  \(8,76\times10^{-17}\);
- máximo \(E_\infty\) de salida entre las 20 variantes:
  \(7,01\times10^{-16}\);
- máximo \(E_\infty\) de coeficientes de entrada:
  \(4,07\times10^{-16}\).

Esto detecta un problema concreto: un perfil interno bruto puede cambiar de
forma material aunque la función y la explicación en variables de entrada no
cambien. Ponderar por el adjunto elimina este reescalado en el caso estudiado,
pero aún debe probarse frente a duplicaciones, unidades muertas y caminos
cancelados.

Este resultado no evalúa formalmente H2b: el piloto promedia las 256 filas
antes de normalizar cada capa y el IC remuestrea los 20 valores ya agregados.
El protocolo candidato exige construir la TV por fila y realizar un bootstrap
jerárquico variante–fila. Por tanto, los umbrales `0,20/0,10` se muestran como
diagnóstico de diseño, no como decisión confirmatoria.

## Reproducción

Con la caché ya verificada:

```bash
.venv/bin/python scripts/run_openxai_gaussian_pilot.py \
  --local-files-only \
  --overwrite
```

La configuración completa usa:

- semilla maestra `20260724`;
- CPU y `float64` como ruta primaria;
- 1.250 filas de evaluación;
- 32 direcciones por entrada;
- 20 variantes por familia;
- 10.000 réplicas bootstrap;
- 256 filas hash-seleccionadas para los perfiles internos;
- 128 filas hash-seleccionadas y 512 nodos por fila para el contraste
  numérico de IG.

El JSON conserva configuración, procedencia, hashes, entorno, métricas
completas, cuantiles, linaje metamórfico y fallos de cada puerta. No contiene
los pesos del checkpoint ni parámetros KAN funcionalmente equivalentes.

## Próximas obligaciones antes del estudio confirmatorio

1. Añadir duplicación, unidades muertas y caminos cancelados.
2. Implementar H4b con una escala absoluta fijada en calibración.
3. Completar la canonización y su prueba frente a las cinco familias.
4. Congelar código, manifiestos y protocolo antes de volver a abrir test.
5. Reproducir desde un entorno limpio y publicar también los resultados
   negativos o no evaluables.
