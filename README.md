# Compilador exacto MLP ↔ KAN: prototipo

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21533619.svg)](https://doi.org/10.5281/zenodo.21533619)

Este repositorio convierte una MLP ReLU entrenada en una KAN lineal a trozos
sin utilizar datos ni reentrenamiento, compila la KAN de vuelta a una MLP y
genera explicaciones funcionalmente fieles.

Incluye además el primer benchmark con un checkpoint público real:
`google/t5-efficient-tiny`, fijado al commit
`3441d7e8bf3f89841f366d39452b95200416e4a9`.

Repositorio canónico:
[`rasorey/exactkan-explainbench`](https://github.com/rasorey/exactkan-explainbench).

## Alcance actual

La entrada debe ser un `torch.nn.Sequential` de la forma:

```text
Linear, ReLU, Linear, ReLU, ..., Linear
```

Para

\[
z_1=W_1x+b_1,\qquad
z_\ell=W_\ell\operatorname{ReLU}(z_{\ell-1})+b_\ell,
\]

la KAN utiliza:

\[
\phi^1_{ji}(t)=W^1_{ji}t,
\qquad
\phi^\ell_{ji}(t)
=W^\ell_{ji}\operatorname{ReLU}(t),\quad \ell\geq2.
\]

Por inducción, ambas redes representan exactamente la misma función en
aritmética real.

Cada arista de una KAN general se representa mediante:

\[
\phi(t)=s\,t+\sum_r c_r\operatorname{ReLU}(t-\tau_r).
\]

Los términos constantes se almacenan como sesgos de nodo. Esto elimina una
ambigüedad: las constantes de distintas aristas no son identificables porque
solo importa su suma.

## Dos caminos de retorno

1. Una KAN canónica no modificada recupera directamente la arquitectura y los
   tensores de la MLP original.
2. Una KAN editada con umbrales distintos por arista sigue compilándose
   exactamente, pero puede necesitar una MLP ReLU más ancha.

## Instalación y ejecución

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest
.venv/bin/python examples/round_trip_demo.py
```

Uso básico:

```python
from exact_kan import kan_to_mlp, mlp_to_kan

kan = mlp_to_kan(trained_mlp)
reconstructed_mlp = kan_to_mlp(kan)
```

## Auditor rápido de interpretabilidad y sesgos

El paquete incluye un orquestador que combina conversión, explicación local,
IG, certificados de región, métricas por subgrupos y cribado de variables
proxy mediante asociación más una intervención directa al baseline. No
reentrena ni modifica la red:

```python
from exact_kan import AuditConfig, audit_model, generate_audit_report

resultado = audit_model(
    trained_mlp,
    X_test,
    feature_names=["edad", "ingresos", "código_postal"],
    targets=y_test,
    sensitive_features={"sexo": sexo_test},
    config=AuditConfig(output_index=0),
)

generate_audit_report(resultado.to_dict(), "artifacts/mi-auditoria")
```

Para ejecutar la demostración determinista con un proxy sembrado:

```bash
.venv/bin/python scripts/run_auditor_demo.py --overwrite
```

Para un modelo propio se incluye `scripts/run_auditor.py`: recibe una factoría
PyTorch de confianza, un `state_dict` opcional y un NPZ con el conjunto de
evaluación. El formato y un ejemplo completo están en
[`docs/AUDITOR.md`](docs/AUDITOR.md#ejecución-sobre-un-checkpoint-propio).

También puede generarse un informe sobre el checkpoint público de OpenXAI ya
fijado por checksum en este repositorio:

```bash
.venv/bin/python scripts/run_openxai_auditor.py \
  --local-files-only --overwrite
```

Este segundo informe explica una red realmente entrenada, pero no evalúa
equidad porque el conjunto Gaussian no publica atributos protegidos.

La validación científica piloto usa además el checkpoint público OpenXAI
Adult (`13→100→100→2`) y un proxy funcional con verdad conocida:

```bash
PYTHONPATH=src .venv/bin/python \
  scripts/run_adult_auditor_benchmark.py --offline --overwrite
```

El diseño cruza dos niveles de asociación, cinco dosis y cinco semillas (50
condiciones). La `v0.1` se conserva como `PILOT_FAIL`: cuatro hipótesis pasaron
y una puerta basada en un efecto normalizado dentro de la ejecución no alcanzó
su umbral. La `v0.2`, declarada explícitamente post hoc, sustituyó esa magnitud
por el cambio absoluto del margen con oráculo exacto y obtuvo `PILOT_PASS`.
Esto es evidencia exploratoria y trazable, no una validación confirmatoria.
El protocolo, la justificación y ambos resultados permanecen disponibles en
[`docs/AUDITOR_SCIENTIFIC_VALIDATION.md`](docs/AUDITOR_SCIENTIFIC_VALIDATION.md)
y `artifacts/adult-auditor-benchmark-v0.*.0/`.

El resultado incluye un JSON estructurado, un informe HTML accesible y seis
gráficos. En la ejecución de referencia, el auditor identifica
`proxy_grupo` como primer candidato, encuentra un gap de selección de `0.275`
y obtiene para ese candidato un score heurístico de `0.422`; además verifica
la equivalencia MLP–KAN con error absoluto máximo de `3.55e-15`.

El backend es algebraicamente exacto para `Sequential(Linear, ReLU, ...,
Linear)`. Otras redes PyTorch diferenciables usan un backend explícitamente
etiquetado como aproximado: los gradientes locales provienen de autograd y los
IG se integran numéricamente. Una diferencia por grupos o un candidato a proxy
es una señal para investigar, no una demostración causal o jurídica de
discriminación. El contrato completo se describe en
[`docs/AUDITOR.md`](docs/AUDITOR.md).

`PiecewiseLinearKANLayer.edge_values(x)` devuelve la contribución individual
de cada arista. `local_affine_explanation` devuelve el Jacobiano local exacto
de una salida seleccionada y su descomposición afín activa.

Para redes ReLU profundas, el repositorio enumera exactamente todos los
intervalos afines del camino recto e integra su Jacobiano constante:

```python
from exact_kan import (
    explain_relu_kan_paths_exact,
    explain_relu_mlp_paths_exact,
)

mlp_path = explain_relu_mlp_paths_exact(
    trained_mlp, inputs, [output_index], baseline=baseline
)
kan_path = explain_relu_kan_paths_exact(
    kan, inputs, [output_index], baseline=baseline
)

assert mlp_path.max_path_completeness_error < 1e-10
```

El modo estricto rechaza un camino que siga una frontera ReLU durante un
intervalo de longitud positiva. `boundary_policy="zero"` permite aplicar de
forma explícita la convención de PyTorch y conserva el diagnóstico de
ambigüedad.

## Piloto OpenXAI Gaussian en desarrollo

La línea de trabajo para `v0.2` añade una ANN tabular pública ya entrenada,
procedente de OpenXAI:

```text
Linear(20,100) → ReLU → Linear(100,100) → ReLU → Linear(100,2)
```

El análisis convierte los logits completos y el margen binario
\(z_1-z_0\), calcula IG exactos profundos en la MLP y la KAN, certifica la
región afín de cada entrada, compara los coeficientes locales y de camino con
la señal generativa reconstruida y ejecuta controles metamórficos de
permutación y reescalado positivo. Los artefactos se descargan desde Harvard
Dataverse y se verifican por tamaño y SHA-256 antes de cargar el `state_dict`
con `weights_only=True`.

Ejecución completa:

```bash
.venv/bin/python scripts/run_openxai_gaussian_pilot.py
```

Reproducción sin red después de llenar la caché:

```bash
.venv/bin/python scripts/run_openxai_gaussian_pilot.py \
  --local-files-only --overwrite
```

El informe regenerable se escribe en
`artifacts/openxai-gaussian-pilot-v0.2.1/report.json`. Este piloto es
exploratorio: el checkpoint original ajustó un escalador separado sobre test
y consultó test durante el entrenamiento. El análisis primario corrige el
primer problema aplicando únicamente el escalador ajustado con train, pero no
puede convertir el test publicado en un holdout independiente.

La formulación, el protocolo y el informe narrativo están en:

- [`docs/THEORY.md`](docs/THEORY.md);
- [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md);
- [`docs/OPENXAI_GAUSSIAN_PILOT.md`](docs/OPENXAI_GAUSSIAN_PILOT.md).

## Benchmark público y dataset en Zenodo

El adaptador extrae
`encoder.block.0.layer.1.DenseReluDense` del checkpoint
`google/t5-efficient-tiny`. Su configuración oficial declara una proyección
ReLU de dimensiones `256 → 1024 → 256`. En modo evaluación, el dropout interno
es la identidad y el submódulo es exactamente:

```text
Linear(bias=False), ReLU, Linear(bias=False)
```

Para construir el dataset local:

```bash
.venv/bin/python -m pip install -e ".[benchmark,test]"
.venv/bin/python scripts/build_zenodo_dataset.py
```

Tras descargar el checkpoint una vez, puede exigirse reproducción sin red:

```bash
.venv/bin/python scripts/build_zenodo_dataset.py --local-files-only
```

La ejecución de referencia produjo 427 registros de tokens y seleccionó los
ocho canales de salida con mayor activación absoluta media. Sus discrepancias
máximas observadas fueron:

- bloque T5 frente a MLP extraída en `float32`: `0`;
- MLP frente a KAN en `float64`: `9.95e-14`;
- VJP de entrada en `float64`: `1.07e-13`;
- completitud de atribución de camino: `1.99e-13`.

El resultado está en
`artifacts/exactkan-explainbench-v0.1.0/` y se excluye de Git porque es
regenerable. Contiene activaciones, índice de tokens, explicaciones, esquema,
entorno, procedencia y `SHA256SUMS`.

La versión publicada del dataset puede consultarse y descargarse desde
[Zenodo](https://zenodo.org/records/21533619). Su DOI específico es
[`10.5281/zenodo.21533619`](https://doi.org/10.5281/zenodo.21533619), y el DOI
conceptual para todas las versiones es
[`10.5281/zenodo.21533618`](https://doi.org/10.5281/zenodo.21533618).

Por precaución, la versión publicada no redistribuye el checkpoint ni los
parámetros KAN equivalentes. El manifiesto referencia cada archivo upstream
mediante una revisión inmutable y SHA-256. El ZIP incluye bajo `software/` la
instantánea exacta del código necesario para reproducirlo, también dedicada
mediante CC0-1.0. `metadata.json` declara `_publication_ready: true` una vez
reconstruido desde el commit y la etiqueta inmutables de la versión, validado
en Zenodo Sandbox e incorporado el DOI. El autor es Rafael Asorey
Cacheda, con las afiliaciones normalizadas de UPCT y POSTLab, y los contenidos
originales se publican bajo CC0-1.0. El DOI de esta versión es
`10.5281/zenodo.21533619`.

## Cita

Si utiliza el dataset, cite la versión publicada:

> Asorey Cacheda, R. (2026). *ExactKAN ExplainBench: exact KAN explanations of
> public pretrained ReLU blocks* (Version 0.1.0) [Dataset]. Zenodo.
> https://doi.org/10.5281/zenodo.21533619

GitHub reconoce también el archivo [`CITATION.cff`](CITATION.cff), que contiene
la cita estructurada y enlaza tanto el código como el registro de Zenodo.

## Financiación

Proyecto
[`PID2023-148214OB-C21`](https://portalinvestigacion.upct.es/proyectos/921368/detalle)
financiado por MICIU/AEI/10.13039/501100011033 y por FEDER, UE.

La referencia reproduce la fórmula indicada por la Agencia Estatal de
Investigación para los Proyectos de Generación de Conocimiento de 2023
([instrucciones de comunicación y publicidad, anexo 1](https://www.aei.gob.es/sites/default/files/inline-files/20240301_Instrucciones-comunicacion-publicidad-ayudas%20OK.pdf)).

## Dos clases de explicación

La explicación local usa la igualdad

\[
f_k(x)=r_k(x)+\sum_i J_{ki}(x)(x_i-\bar{x}_i).
\]

Es exacta para el punto y la región lineal activa. Si el camino desde el
baseline cruza regiones, `r_k(x)` no es necesariamente `f_k(baseline)`.

Para el bloque `Linear-ReLU-Linear`, el proyecto también integra
analíticamente el gradiente sobre el segmento recto desde el baseline. Cada
preactivación oculta es afín en ese camino y cruza cero como máximo una vez,
por lo que su fracción activa se calcula de forma cerrada. Los Integrated
Gradients resultantes satisfacen:

\[
\sum_i IG_{ki}=f_k(x)-f_k(\bar{x})
\]

sin cuadratura numérica.

En el benchmark, las características son canales ocultos del Transformer. Las
explicaciones son fieles a la función y al camino elegido, pero no son causales,
únicas ni automáticamente semánticas.

## Qué significa «exacto»

- **Exactitud matemática:** las expresiones representan la misma función.
- **Round-trip estructural:** para una KAN canónica se recuperan los pesos y
  sesgos de la MLP tensor a tensor.
- **Equivalencia numérica:** en coma flotante pueden variar los últimos bits
  porque cambia el orden de algunas sumas.
- **Gradientes:** `compare_models` compara un único producto
  vector–Jacobiano (VJP), no el Jacobiano completo. Coincide fuera de los
  puntos de quiebro relevantes.

El compilador general representa un término lineal mediante
`x = ReLU(x) - ReLU(-x)`. La igualdad funcional es global, pero esta
representación introduce un quiebro computacional artificial en `x = 0`:
PyTorch asigna derivada cero a ambas ReLU en ese punto. Por ello, una KAN y su
MLP compilada pueden tener la misma función y devolver subgradientes de
`autograd` distintos exactamente sobre esos hiperplanos.

No se promete igualdad bit a bit entre la MLP y la evaluación genérica de la
KAN. Las pruebas usan `float64` en CPU con tolerancias estrictas.

## Limitaciones deliberadas

El compilador genérico todavía no admite `BatchNorm`, convoluciones, conexiones
residuales, GELU/SiLU, atención, cuantización ni módulos arbitrarios. El
adaptador T5 no convierte el Transformer completo: solo su submódulo
`DenseReluDense` evaluado sin dropout; `LayerNorm`, residual y atención quedan
fuera.

La KAN equivalente no es automáticamente más sencilla que la MLP. La primera
versión permite inspeccionar aristas, sensibilidad local e Integrated
Gradients exactos, pero vincular canales ocultos con conceptos humanos requiere
experimentos adicionales.

## Siguientes hitos

1. Publicar y verificar el sello inicial del protocolo ACSIncome v1.0.0.
2. Ejecutar la ingestión ciega y entrenar las 30 semillas registradas.
3. Publicar y verificar el segundo sello previo al desbloqueo de evaluación.
4. Ejecutar una sola vez H1–H4 y publicar también cualquier fallo o desviación.
5. Extender la validación a más arquitecturas ReLU y dominios públicos.
