# Especificación de ExactKAN ExplainBench

## Objetivo

El dataset registra conversiones exactas de bloques MLP ReLU procedentes de
checkpoints públicos y explicaciones calculadas sobre sus KAN lineales a
trozos equivalentes. Cada registro debe permitir distinguir:

1. procedencia del checkpoint;
2. equivalencia funcional medida;
3. explicación local de la función;
4. interpretación semántica, que no se presume causal.

La versión inicial usa el bloque feed-forward
`encoder.block.0.layer.1.DenseReluDense` de
`google/t5-efficient-tiny`. El bloque se evalúa en modo inferencia, donde su
`Dropout` es la identidad, y se extrae como `Linear-ReLU-Linear`.

## Unidad de observación

Una fila representa un token no especial de un texto de calibración. Las
características de entrada son los 256 canales ocultos normalizados que recibe
el bloque feed-forward. No son palabras ni variables humanas. Las explicaciones
describen sensibilidad y contribución funcional en ese espacio oculto.

Los textos de calibración están escritos para este proyecto, no contienen datos
personales y se versionan junto al pipeline.

## Artefactos del release

El constructor genera un directorio autocontenido:

```text
exactkan-explainbench-vX.Y.Z/
├── README.md
├── CITATION.cff
├── LICENSE
├── metadata.json
├── zenodo_payload.json
├── provenance.json
├── source_manifest.json
├── schema.json
├── environment.json
├── SHA256SUMS
├── data/
│   ├── samples.npz
│   ├── sample_index.jsonl
│   ├── explanations.npz
│   ├── explanation_summary.json
│   └── equivalence_report.json
├── inputs/
│   ├── benchmark_spec.json
│   ├── calibration.jsonl
│   ├── zenodo_metadata.template.json
│   └── zenodo_metadata.legacy.template.json
├── scripts/
│   └── reproduce.py
├── software/
│   ├── SOURCE_SNAPSHOT.json
│   ├── LICENSE
│   ├── pyproject.toml
│   ├── src/exact_kan/
│   └── tests/
└── licenses/
    ├── DATA_LICENSE.md
    └── UPSTREAM.md
```

`samples.npz` contiene activaciones de entrada y salida del bloque original.
`explanations.npz` contiene, para cada salida seleccionada, coeficientes locales,
contribuciones centradas, residuales e Integrated Gradients exactos. La
igualdad local almacenada por muestra es:

\[
f_k(x)=r_k(x)+\sum_i J_{ki}(x)(x_i-\bar{x}_i).
\]

Es exacta salvo redondeo numérico. Si el segmento entre la media
\(\bar{x}\) y \(x\) cruza regiones, el residual no debe interpretarse como
\(f_k(\bar{x})\).

La atribución de camino enumera analíticamente los cruces de las
preactivaciones ocultas y satisface:

\[
\sum_i IG_{ki}=f_k(x)-f_k(\bar{x}).
\]

`zenodo_payload.json` usa el esquema moderno de registros de
Zenodo/InvenioRDM, con las dos afiliaciones del autor separadas y la licencia
`cc0-1.0`. También identifica de forma normalizada a la Agencia Estatal de
Investigación mediante su ROR, registra la ayuda `PID2023-148214OB-C21` con
título, número y URL, y conserva en la descripción la fórmula de reconocimiento
exigida por la AEI. La plantilla legacy se conserva únicamente como referencia
para la API histórica de deposiciones.

## Política de redistribución

El release predeterminado no incluye el checkpoint original ni los parámetros
KAN funcionalmente equivalentes. `scripts/reproduce.py` descarga el checkpoint
desde su origen utilizando una revisión inmutable y vuelve a ejecutar la
conversión. Esta decisión reduce el riesgo de redistribuir un sustituto del
modelo y conserva los controles de acceso del proveedor.

Cada fuente debe declarar su licencia, URL, revisión completa, archivos
consultados y hashes cuando estén disponibles. Una fuente nueva no se admite
automáticamente por el hecho de estar publicada: debe superar una revisión de
licencia separada.

## Versionado

- `PATCH`: documentación o metadatos sin cambio en las filas publicadas.
- `MINOR`: nuevas fuentes o filas compatibles con el esquema existente.
- `MAJOR`: cambio incompatible de esquema o significado.

Cualquier cambio de bytes en los datos archivados produce una nueva versión de
Zenodo. La cita reproducible debe usar el DOI de versión; el DOI conceptual se
reserva para referirse a toda la serie.

## Estado de publicación

El paquete local es un candidato, no un depósito publicado. Los contenidos
originales se dedican al dominio público mediante CC0-1.0; el checkpoint
upstream no se redistribuye y conserva su licencia Apache-2.0. La instantánea
del código exacto usada para construir el dataset se incluye en `software/`
bajo CC0-1.0. Antes de enviar el paquete a Zenodo debe generarse desde un
commit y tag inmutables, validarse en el sandbox de Zenodo e incorporar el DOI
definitivo a la cita.
