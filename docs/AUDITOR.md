# Auditor Exact-KAN

## Objetivo

El auditor toma una red PyTorch preentrenada, un conjunto de evaluación y
metadatos comprensibles de sus características. Produce tres tipos de salida:

1. qué dependencias funcionales utiliza globalmente la red;
2. por qué tomó determinadas decisiones individuales;
3. dónde aparecen diferencias por grupos y candidatos a variables proxy.

La KAN es una representación intermedia para instrumentar el cálculo. No se
considera por sí sola una explicación ni un certificado de equidad.

## API mínima

```python
from exact_kan import AuditConfig, audit_model

resultado = audit_model(
    model,
    inputs,
    feature_names=feature_names,
    baseline=baseline,
    targets=targets,
    sensitive_features={
        "sexo": sexo,
        "grupo_edad": grupo_edad,
    },
    config=AuditConfig(
        positive_class_index=1,
        classification_threshold=0.5,
        local_samples=12,
        bootstrap_replicates=1000,
    ),
)
```

`inputs` debe tener forma `(muestras, características)`. `targets` es opcional,
pero sin etiquetas solo puede medirse disparidad en resultados, no diferencias
de error. Los atributos protegidos se usan exclusivamente para auditar; nunca
se incorporan automáticamente a la entrada del modelo.

## Dos niveles de exactitud

### Backend exacto

Para una MLP `Linear, ReLU, ..., Linear`:

- conversión algebraicamente exacta a KAN lineal a trozos;
- round-trip tensor a tensor;
- mapa afín local y región certificada;
- Integrated Gradients exactos por enumeración de intervalos afines;
- comprobación de completitud y equivalencia numérica.

Si hay dos logits, por defecto se explica el margen
`logit[positivo] - logit[otro]`, no un logit aislado.

### Backend aproximado

Para otros módulos PyTorch diferenciables:

- derivadas locales mediante autograd;
- IG mediante regla del punto medio;
- error de completitud declarado;
- sin conversión KAN global ni certificado de región.

El informe nunca presenta este modo como equivalencia exacta.

La auditoría conductual actual es binaria. Acepta una salida escalar o dos
logits; una red multiclase debe envolverse primero en un módulo escalar que
represente de forma explícita la pregunta uno-contra-el-resto que se desea
auditar. Esto evita mezclar métricas de una clase con explicaciones de otra.

## Interpretación de las salidas

El análisis global ordena características por la media de su contribución
local absoluta. Esta magnitud combina la escala de las entradas con la
sensibilidad del modelo y depende del baseline.

Para cada caso local se informa de:

- score, predicción y etiqueta;
- coeficiente local;
- contribución local centrada;
- Integrated Gradient;
- cruces a lo largo del camino;
- radio certificado de la región afín, cuando existe.

Un IG elevado demuestra dependencia funcional sobre el camino elegido. No
demuestra que la característica sea una causa del fenómeno predicho.

## Auditoría de subgrupos

Con etiquetas binarias se calculan, globalmente y por intersecciones de los
atributos suministrados:

- prevalencia y tasa de selección;
- accuracy, TPR, FNR, FPR y TNR;
- PPV, NPV y Brier;
- gaps `máximo - mínimo` y ratios `mínimo / máximo`;
- intervalos Wilson para las tasas binomiales y distribuciones bootstrap
  descriptivas reproducibles.

Cuando un denominador no tiene soporte, la métrica es indefinida. En el objeto
Python se representa mediante `NaN`; al serializarse a JSON se convierte en
`null`.

Los extremos `máximo-mínimo` y `mínimo/máximo` sirven para localizar dónde
mirar, pero no constituyen por sí mismos un contraste de paridad. El auditor
publica los recuentos que sustentan cada tasa y marca los grupos con poco
soporte; una conclusión confirmatoria exige definir de antemano el grupo de
referencia, el daño relevante y el diseño inferencial.

## Cribado de proxies

Para cada entrada y atributo protegido se combina:

\[
\text{score de candidato}
=
\text{asociación de grupos}
\times
\text{influencia funcional normalizada}.
\]

La asociación se mide mediante el cociente de correlación y la influencia se
estima sustituyendo directamente una entrada por su baseline y midiendo el
cambio medio absoluto del score y la tasa de decisiones que cambian. Esta es
una intervención sobre el cálculo del modelo, no un contrafactual causal del
mundo: puede crear combinaciones poco plausibles. El resultado solo prioriza
candidatos para una investigación posterior y no establece que el uso sea
causal, ilegítimo o discriminatorio. El score se normaliza dentro de cada
ejecución: sirve para ordenar candidatos, no para comparar modelos o datasets.

También se publica el cambio medio absoluto del **escalar explicado**. Para
dos logits es el margen `logit[positivo]−logit[otro]`; para una salida escalar,
esa propia salida. A diferencia del score compuesto normalizado, esta magnitud
conserva las unidades de la función auditada y puede compararse entre
condiciones únicamente cuando modelo objetivo, escala y escalar explicado son
los mismos. El piloto Adult utiliza esa magnitud porque el mecanismo sembrado
proporciona un valor oráculo exacto.

El protocolo y el historial completo —incluido el `PILOT_FAIL` inicial— están
en [`AUDITOR_SCIENTIFIC_VALIDATION.md`](AUDITOR_SCIENTIFIC_VALIDATION.md).

## Informe

```python
from exact_kan import generate_audit_report, write_audit_json

write_audit_json(resultado, "artifacts/audit/audit.json")
generate_audit_report(resultado.to_dict(), "artifacts/audit")
```

Se generan:

- `audit.json`, para reproducción y análisis automático;
- `informe_auditoria.html`, navegable y accesible;
- gráficos de dependencias globales, caso local, diferencias por grupos,
  proxies y errores de validación.

## Ejecución sobre un checkpoint propio

La interfaz de línea de órdenes separa la arquitectura del checkpoint. La
factoría es una función Python de confianza, sin argumentos, que construye el
`torch.nn.Module`; el checkpoint solo contiene su `state_dict`. Los datos se
leen de un NPZ sin objetos serializados:

```bash
.venv/bin/python scripts/run_auditor.py \
  --model-factory paquete.modelo:construir_modelo \
  --checkpoint checkpoint.pt \
  --data evaluacion.npz \
  --inputs-key X \
  --targets-key y \
  --sensitive sexo=sex \
  --sensitive edad=age_band \
  --feature-names nombres.json \
  --output-dir artifacts/mi-auditoria
```

El NPZ debe contener una matriz numérica `X` y, si se indican, vectores `y`,
`sex` y `age_band` de la misma longitud. En esta primera versión, las
categorías sensibles de la interfaz general deben estar codificadas de forma
numérica. `nombres.json` es una lista JSON de nombres en el mismo orden que las
columnas de `X`.

Por defecto se conserva el tipo numérico del modelo. En un Mac con MPS, un
modelo `float64` se ejecuta automáticamente en CPU porque MPS no admite ese
tipo; puede solicitarse `--dtype float32` para usar MPS.

## Límites actuales

- El backend exacto público cubre MLP densas ReLU con entrada tabular 2-D.
- CNN, residuales y transformers todavía requieren adaptadores de operadores.
- Una interpretación global compacta no está garantizada: una red puede tener
  un número enorme de regiones.
- El baseline, el preprocesado, el umbral y la población evaluada forman parte
  de la pregunta y deben documentarse.
- Las métricas de equidad no son intercambiables y algunas pueden ser
  incompatibles; su elección depende del daño y del contexto de uso.
- Los atributos sensibles continuos deben discretizarse con una regla fijada
  antes de la auditoría; tratarlos como categorías individuales genera grupos
  sin soporte y comparaciones engañosas.
