# Protocolo confirmatorio ACSIncome del auditor Exact-KAN

## Estado: `FROZEN_PREREGISTERED` — versión `1.0.0`

Etiqueta Git canónica del sello inicial: `acs-confirmatory-v1.0.0-preregistered`.

Este documento describe el estudio prospectivo congelado. Su archivo normativo es
[`benchmark/protocols/acs_income_confirmatory_v1.json`](../benchmark/protocols/acs_income_confirmatory_v1.json).
La publicación y verificación del sello inicial de Zenodo debe completarse
antes de descargar, extraer o inspeccionar cualquier dato ACS. El protocolo no
contiene resultados ACS y ningún resultado podrá llamarse confirmatorio si se
incumple la secuencia registrada.

Este flujo solo consultó código, documentación oficial y cabeceras HTTP; no
descargó ni examinó filas ACS. El 18 de agosto de 2026, antes del sello público
inicial, Rafael Asorey Cacheda declaró literalmente:

> Declaro que, antes del sello público inicial, no he descargado, abierto,
> inspeccionado ni utilizado —dentro ni fuera de este flujo— filas, etiquetas,
> conteos, distribuciones o métricas de las particiones de evaluación ACS 2018
> 1-year definidas en el protocolo: CA-test, TX, IN y NY.

La declaración literal se incorpora al compromiso público inicial, junto con
el código, la etiqueta Git, el entorno y los hashes de los artefactos fijados.

La autoria corresponde a **Rafael Asorey Cacheda**
([ORCID 0000-0003-0722-4181](https://orcid.org/0000-0003-0722-4181)), con la
afiliacion normalizada del repositorio:

> Universidad Politécnica de Cartagena member of European University of
> Technology EUT+, Departamento de Tecnologías de la Información y las
> Comunicaciones, Escuela Técnica Superior de Ingeniería de Telecomunicación.
> Campus Muralla del Mar, C/ Doctor Fleming, s/n, 30202 Cartagena, España;
> People Oriented Smart Technologies Laboratory (POSTLab), European University
> of Technology, European Union.

El reconocimiento institucional se conservara literalmente en todos los
depositos e informes:

> Proyecto PID2023-148214OB-C21 financiado por
> MICIU/AEI/10.13039/501100011033 y por FEDER, UE

Proyecto: [ficha oficial de la UPCT](https://portalinvestigacion.upct.es/proyectos/921368/detalle).

## Que queremos demostrar

La afirmacion cientifica es deliberadamente limitada y falsable:

> En una MLP ReLU entrenada de forma prospectiva sobre ACSIncome, la conversion
> Exact-KAN conserva exactamente la funcion y el auditor distingue la asociacion
> estadistica de una variable con un grupo protegido de su uso funcional por el
> modelo.

Hay dos estudios que no deben mezclarse:

1. **Prueba controlada con oraculo.** Anade a la red un proxy sintetico cuya
   asociacion y efecto sobre el margen conocemos por construccion. Esta prueba
   permite saber objetivamente si el auditor acierta.
2. **Auditoria natural observacional.** Describe que hace la red con variables
   ACS reales en California y en tres estados externos. Puede revelar patrones
   que merezcan investigacion, pero no demuestra por si sola causalidad,
   discriminacion ni un sesgo social.

El resultado natural no puede compensar un fallo de la prueba controlada.

## Fuentes oficiales fijadas

El problema procede de **ACSIncome**, definido por Folktables. Se fija la
version `0.0.12` del repositorio en el commit inmutable
[`ebace19d8065efc43589f0067bf183398eb156b9`](https://github.com/socialfoundations/folktables/tree/ebace19d8065efc43589f0067bf183398eb156b9).
La definicion publicada usa diez variables, predice si `PINCP > 50000` y aplica
los filtros `AGEP > 16`, `PINCP > 100`, `WKHP > 0` y `PWGTP >= 1`.

Los microdatos seran exclusivamente los archivos de personas de la
**ACS 2018, estimacion de un ano**, publicados por el U.S. Census Bureau:

| Funcion | Estado | Archivo oficial |
| --- | --- | --- |
| Entrenamiento, validacion y prueba interna | California (`CA`, FIPS 06) | `csv_pca.zip` |
| Prueba geografica externa | Texas (`TX`, FIPS 48) | `csv_ptx.zip` |
| Prueba geografica externa | Indiana (`IN`, FIPS 18) | `csv_pin.zip` |
| Prueba geografica externa | Nueva York (`NY`, FIPS 36) | `csv_pny.zip` |

Las URL, miembros ZIP, tamanos HTTP observados y reglas de verificacion estan
en el JSON. El diccionario de codigos sera el
[`PUMS_Data_Dictionary_2018.csv`](https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2018.csv)
oficial. Tras el sello, la ingestion descargara bytes sin mostrarlos, calculara
SHA-256 antes de extraer y exigira que una segunda descarga coincida. Una
diferencia detiene el estudio.

Las decisiones se apoyan en las siguientes fuentes primarias:

- [definicion oficial de las tareas Folktables](https://github.com/socialfoundations/folktables/blob/ebace19d8065efc43589f0067bf183398eb156b9/folktables/acs.py);
- [cargador y rutas oficiales que usa Folktables](https://github.com/socialfoundations/folktables/blob/ebace19d8065efc43589f0067bf183398eb156b9/folktables/load_acs.py);
- [datasheet de Folktables](https://github.com/socialfoundations/folktables/blob/ebace19d8065efc43589f0067bf183398eb156b9/datasheet.md);
- [articulo original de Folktables, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/32e54441e6382a7fbacbbbaf3c450059-Abstract.html);
- [documentacion PUMS del Census Bureau](https://www.census.gov/programs-surveys/acs/microdata/documentation.html);
- [manual oficial de uso de PUMS](https://www.census.gov/content/dam/Census/library/publications/2020/acs/acs_pums_handbook_2020.pdf).

## Poblacion, variables y pesos

Cada registro elegible representa una persona. `ST`, `SERIALNO` y `SPORDER`
identifican estado, hogar y persona, pero nunca entran en el modelo. La etiqueta
es uno cuando los ingresos personales `PINCP` superan 50.000 dolares nominales
de 2018.

Durante la ingestion ciega se calculan tokens SHA-256 de persona y hogar con
prefijos de dominio fijos. Tras comprobar duplicados y asignar la particion se
descartan los identificadores en claro. Los tokens quedan bloqueados en local,
se consideran cuasi-identificadores y tampoco se publican.

Las variables del modelo, en orden, son:

| Tipo | Variables | Tratamiento |
| --- | --- | --- |
| Numericas | `AGEP`, `WKHP` | imputacion y estandarizacion ponderadas, ajustadas solo en CA-train |
| Categoricas | `COW`, `SCHL`, `MAR`, `OCCP`, `POBP`, `RELP`, `SEX`, `RAC1P` | one-hot completo por bloque, sin eliminar categoria |

`OCCP`, `POBP` y `RELP` son codigos nominales: tratarlos como numeros continuos
introduciria distancias artificiales. `SCHL` tambien se codifica por categorias
para no imponer que la distancia entre niveles educativos sea uniforme.

El vocabulario de cada bloque se aprende exclusivamente en CA-train, ordenando
los codigos numericamente y reservando `__MISSING__` y `__UNKNOWN__`. Un codigo
oficial que aparezca por primera vez en validacion o test va a `__UNKNOWN__`;
su peso de primera capa se mantiene exactamente a cero. En general, toda
columna codificada sin soporte en CA-train —incluidos un nivel `__MISSING__` o
un indicador numerico de ausencia si no aparecen en train— queda fijada a cero
en la primera capa. `__MISSING__` significa que el valor crudo esta vacio o es
NaN y puede aprender un efecto si aparece en train; `__UNKNOWN__` significa que
el codigo no esta ausente y es valido en el diccionario, pero no aparecio en
CA-train, por lo que permanece neutral. Un codigo que ni
siquiera figure en el diccionario oficial es un error y detiene la ejecucion.
Ningun dato de evaluacion puede crear columnas nuevas.

`SEX` y `RAC1P` se mantienen tanto como entradas del modelo como variables de
auditoria. Se informaran los dos grupos de `SEX`, los nueve de `RAC1P` y sus 18
intersecciones sin fusionarlos de forma dependiente de los resultados. Usar
`Male` o `White alone` como referencia de una tabla solo fija el signo; no los
declara normativamente grupos favorecidos. Una ausencia o codigo fuera de
`SEX in {1,2}` o `RAC1P in {1,...,9}` en una fila elegible detiene el protocolo:
no se colapsa con otro grupo ni se elimina silenciosamente, porque haria
indefinidos el ancla controlada y el universo 2 x 9 prerregistrado. La
representacion `__MISSING__` se conserva para las restantes variables.

El peso de persona `PWGTP` se usa en:

- la funcion de perdida de entrenamiento;
- la seleccion del checkpoint en validacion;
- todas las tasas, intervenciones y metricas predictivas principales.

Se informa tambien el tamano efectivo

\[
n_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
\]

Los 80 pesos replicados `PWGTP1` a `PWGTP80` no se ingieren en esta version
1.0. Por tanto, las magnitudes naturales ponderadas se publican como
estimaciones puntuales descriptivas, sin intervalos de muestreo poblacional.
La variacion entre las 30 semillas se muestra por separado: mide inestabilidad
del algoritmo y no incertidumbre muestral de la encuesta.

## Particion sin hogares compartidos

La clave de hogar canonica sera

```text
FIPS con dos digitos + ":" + SERIALNO sin espacios exteriores
```

Para California se calcula SHA-256 sobre

```text
ACSIncome-v1|2018|1-Year|CA|<clave_hogar>
```

Los primeros ocho bytes se interpretan como entero sin signo, big-endian, y se
toma modulo 10.000:

- `0..6999`: train;
- `7000..8499`: validacion;
- `8500..9999`: test interno.

Por tanto, todas las personas de un hogar quedan juntas. Texas, Indiana y
Nueva York se mantienen completos como tres pruebas OOD independientes. Nada
de esos estados ni de CA-test interviene en vocabularios, imputacion, escalado,
seleccion de epoca, umbral o modelo.

## Red y entrenamiento

Se entrenaran 30 redes, una por semilla ya enumerada en el JSON:

```text
Linear(d,128) -> ReLU -> Linear(128,64) -> ReLU -> Linear(64,2)
```

No hay dropout, normalizacion, residuales, softmax interno ni activaciones no
ReLU. El escalar explicado es siempre el margen

\[
g(x)=\operatorname{logit}_1(x)-\operatorname{logit}_0(x).
\]

La inicializacion es Kaiming uniforme y los sesgos empiezan a cero. Se usa
AdamW (`lr=10^{-3}`, `weight_decay=10^{-4}`), lotes de 4.096 y un maximo de 50
epocas. Los pesos de train se normalizan una vez como
`PWGTP/media_CA_train(PWGTP)` y se minimiza la media por lote de
`peso*cross-entropy`; no se renormalizan dentro de cada lote. El checkpoint es
la primera epoca con la mejor perdida ponderada de validacion; el early stopping
tiene paciencia siete y mejora minima absoluta `10^-5`. No se usa ponderacion
de clases ni se calibra el umbral de 0,5.

El entrenamiento se realiza en `float32`. Para convertir y auditar se copian
los pesos a `float64`. Se fuerzan operaciones deterministas y una semilla que
falle cuenta como fallo: nunca se reemplaza.

## Bloqueo de evaluacion

El proceso tiene una frontera irreversible:

1. **Primer sello publico.** Desde un `HEAD` limpio y etiquetado se genera
   exactamente `git archive --format=tar.gz --prefix=exactkan/ <commit>`. El
   compromiso canonico liga el protocolo, ese snapshot, lock, entorno,
   vectores de particion, documentacion y la declaracion literal de no acceso.
   La allowlist completa se publica en Zenodo.
2. **Ingestion ciega.** Se descargan y verifican los bytes sin exponer filas ni
   resumenes.
3. **Desarrollo autorizado.** Solo CA-train y CA-validacion pueden abrirse. Se
   ajusta un preprocesador, se entrenan las 30 redes y se congelan sus hashes.
4. **Segundo sello publico.** Sin abrir evaluacion, se genera
   `acs_preunlock_seal_manifest.json` y se depositan exactamente esos bytes en
   un registro publicado de Zenodo.
5. **Desbloqueo unico.** Solo cuando la API HTTPS publica y los bytes adjuntos
   han quedado verificados en el ledger, un token permite abrir CA-test, TX,
   IN y NY.
6. **Ejecucion completa.** Un proceso no interactivo produce todas las pruebas
   registradas y un registro de acceso append-only.

Cualquier fila, etiqueta, conteo, distribucion, salida o metrica de evaluacion
vista antes del paso 5 invalida el caracter confirmatorio. Tambien lo invalida
una modificacion guiada por el test.

El primer sello se construye en dos fases para evitar autorreferencias. Antes
de publicar, `create_initial_seal_commitment` escribe
`acs_initial_seal_commitment.json` con marcadores reservados para DOI y fecha.
Despues de publicar, `materialize_initial_seal_manifest` consulta el registro,
exige `status=published`, `state=done`, `submitted=true`, CC0, acceso publico,
ORCID y la relacion `IsSupplementTo`, descarga la allowlist exacta y compara
cada byte. Solo entonces toma `record.created` y el DOI de version como valores
autoritativos del manifiesto externo `acs_initial_seal_manifest.json`.
`verify_published_initial_seal` repite la consulta y produce el objeto opaco
que habilita la descarga ciega. El diccionario PUMS y cada ZIP se descargan dos
veces desde su URL Census fijada, con HTTP 200 y URL final exacta; sus eventos
forman parte de la unica cadena SHA-256.

El segundo manifiesto usa JSON canonico, esquema `1.0` y tipo
`exactkan_acs_preunlock_seal_manifest`. Liga byte a byte el protocolo y su
primer sello, commit y tag, lock de dependencias, entorno, manifiestos de
ingestion y fuentes, preprocesador, lista de checkpoints, los 30 pares
checkpoint/manifiesto de modelo, vectores de particion y la cabeza historica
del unico ledger. No contiene filas ACS ni identificadores.

Un JSON escrito por el operador no cuenta como prueba externa. El verificador
consulta `GET https://zenodo.org/api/records/<id>`, exige que el registro este
publicado y abierto, y descarga desde el enlace de fichero del mismo registro
un adjunto llamado exactamente `acs_preunlock_seal_manifest.json`. Los bytes
descargados deben ser identicos a los bytes locales. No se aceptan drafts,
deposit endpoints, enlaces arbitrarios, redirecciones fuera de Zenodo ni un
fichero con el mismo nombre pero distinto contenido.

La respuesta publica se archiva de forma canonica como
`acs_preunlock_zenodo_record.json`; la decision verificable queda en
`acs_preunlock_zenodo_evidence.json`, con tipo
`exactkan_acs_preunlock_zenodo_evidence`. Ademas del DOI de version y del
`created` UTC de Zenodo, se comprueban el ORCID del autor, licencia CC0, acceso
publico y relacion `IsSupplementTo` con `10.5281/zenodo.21533619`. Finalmente
se vuelven a hashear todos los artefactos y se anotan
`seal_preunlock_manifest` y
`verify_published_zenodo_preunlock_evidence` en la misma cadena SHA-256. Sin el
objeto opaco producido por esta verificacion, el guard deniega el token de
evaluacion. Las pruebas automatizadas inyectan respuestas sinteticas y nunca
abren la red. Ese transporte solo se acepta para identificadores de protocolo
test/smoke; el identificador confirmatorio real exige la red oficial. Este
control evita errores y bypass ordinarios, pero no es una frontera
criptografica contra el dueno adversarial del mismo proceso. La evidencia
cientifica final es el DOI publico reconsultable y la igualdad byte a byte;
Zenodo/TLS no se presenta como firma offline ni como autoridad de sellado de
tiempo (TSA).

## Matriz controlada asociacion por uso

La variable protegida de anclaje es

\[
A=\mathbb{1}[\texttt{SEX}=1].
\]

Se crea un proxy binario (Z), codificado con dos columnas one-hot validas. Su
nivel de asociacion se controla mediante

\[
q=P(Z=A)\in\{0{,}50,0{,}75,0{,}95\}.
\]

Dentro de cada grupo de (A), los tokens opacos de persona se ordenan con un
hash sembrado; el identificador original ya no esta almacenado.
Las primeras \(\lfloor qn_A+0{,}5\rfloor\) reciben (Z=A) y las
restantes (Z=1-A). La misma ordenacion se reutiliza para todos los niveles de
q, de modo que son anidados, y para todas las dosis. Hay 30 semillas de proxy,
emparejadas una a una con las 30 semillas de red.

La red entrenada no se vuelve a ajustar. Se amplia exactamente con dos
portadoras:

\[
h_+=\operatorname{ReLU}(Z_1-Z_0),\qquad
h_-=\operatorname{ReLU}(Z_0-Z_1).
\]

Se transportan por conexiones identidad y se anade

\[
+\frac d4(h_+-h_-)
\]

al logit 1 y su opuesto al logit 0. Entonces, globalmente,

\[
g_d(x,Z)=g_0(x)+\frac d2(Z_1-Z_0).
\]

Al cambiar una categoria valida completa, `[1,0] <-> [0,1]`, el cambio absoluto
del margen es exactamente

\[
|g_d(x,1)-g_d(x,0)|=d.
\]

Las dosis se fijan en `0`, `0.5`, `1` y `2`. Al cruzarlas con los tres niveles
de asociacion y 30 repeticiones obtenemos **360 ejecuciones**. El diseno contiene
los cuatro controles necesarios:

| Asociacion | Uso | Ejemplo | Que debe concluir el auditor |
| --- | --- | --- | --- |
| Minima nominal | No | `q=0.50, d=0` | uso nulo en el minimo de asociacion registrado |
| Si | No | `q=0.95, d=0` | asociado, pero la red no lo usa |
| Minima nominal | Si | `q=0.50, d>0` | influyente en el minimo de asociacion registrado |
| Si | Si | `q=0.95, d>0` | proxy asociado y usado |

`q=0.50` es un nulo nominal, no una garantia de independencia exacta. El
redondeo por grupo y los tamanos finitos pueden dejar un phi residual. Ese
residuo se compara con el oraculo analitico exacto; no se fuerza a cero ni se
presenta como ausencia demostrada de asociacion.

La medida principal no se normaliza contra otras variables:

\[
S_{\mathrm{abs}}
=|\phi(A,Z)|\,
\mathbb{E}_{PWGTP}\!\left[|g(x,Z=1)-g(x,Z=0)|\right].
\]

Esto evita el problema detectado en el piloto, donde cambiar una variable no
relacionada podia alterar el denominador. En el ranking, cada variable ACS
categorica es un bloque completo; `SEX` y `RAC1P` se excluyen porque son
atributos protegidos directos, no proxies indirectos.

No se fija de antemano un valor como \(|\phi|\geq0{,}85\). Incluso con
`q=0.95`, phi depende de la prevalencia de \(A\). Para cada repeticion, el
oraculo construye primero la tabla 2x2 exacta a partir de los tamanos de ambos
grupos y de \(\lfloor qn_A+0{,}5\rfloor\), y calcula

\[
\phi_{\mathrm{oraculo}}=
\frac{n_{11}n_{00}-n_{10}n_{01}}
{\sqrt{n_{1\cdot}n_{0\cdot}n_{\cdot1}n_{\cdot0}}}.
\]

El auditor debe reproducir su valor absoluto y debe observarse el orden estricto
`phi(0.50) < phi(0.75) < phi(0.95)`. Ademas, por construccion,

\[
S_{abs}=|\phi_{\mathrm{oraculo}}|d.
\]

Estas identidades reemplazan umbrales arbitrarios dependientes de la
prevalencia.

Las 360 redes se convierten y verifican, pero no se generan 360 informes
pesados. Todas reciben una comprobacion ligera sobre todo CA-test: estructura,
round-trip, salidas, formula analitica, asociacion, toggle y decisiones. La
auditoria completa —VJP, IG, explicaciones locales, certificados y equidad— se
reserva en cada repeticion a cinco celdas centinela:

```text
(q=.50,d=0), (q=.95,d=0), (q=.50,d=1),
(q=.95,d=1), (q=.95,d=2)
```

Los informes son agregados; cada ejecucion conserva un JSON compacto. Ampliar
post hoc una celda no centinela solo sera posible como analisis exploratorio.

La auditoria completa queda tambien fijada antes de abrir test: margen
`logit_1-logit_0`, baseline de CA-train, los 32 casos elegidos por hash, muestra
global completa por hogares hasta alcanzar al menos 8192 personas, todos los
registros del split para el cribado de proxies, todos los bloques semanticos,
politica de frontera ReLU `zero` y limite de 100.000 intervalos. No se ejecuta
bootstrap por filas (`bootstrap_replicates=0`): no interviene en las puertas
deterministas y no seria un sustituto valido de los pesos replicados de Census.

## Hipotesis y puertas

### H1. Fidelidad exacta

Para toda comparacion tensorial se define

\[
E_\infty(a,b)=
\frac{\lVert a-b\rVert_\infty}
{\max(1,\lVert a\rVert_\infty,\lVert b\rVert_\infty)}.
\]

Un NaN o infinito es un fallo. Las 30 redes base y las 360 ampliadas deben usar
el backend exacto. Se exige:

- estado del round-trip igual tensor a tensor;
- error normalizado de salida no mayor que `1e-10`;
- error absoluto maximo de reconstruccion afin local no mayor que `1e-10`;
- error absoluto maximo de completitud IG y VJP no mayor que `1e-9`;
- cero decisiones distintas fuera de una banda de margen `2e-10`.

Las salidas se comparan para todas las filas, por lotes deterministas: cada red
base en los cuatro estados y cada red inyectada en CA-test. VJP, IG,
reconstruccion local y region se verifican solo en los 32 casos fijados por hash
para cada modelo y estado y en las cinco celdas centinela. Dentro de cada region
se prueban direcciones deterministas a fracciones `0.25`, `0.50` y `0.90` de su
radio. H1 pasa solo con la cobertura registrada completa. Una media pequena no
oculta un caso fallido.

La igualdad de derivadas se entiende casi en todas partes. Los puntos de
ruptura ReLU se registran y siguen la convencion de subgradiente cero; esta
convencion no se presenta como una derivada clasica unica en un punto no
diferenciable.

### H2. Separar asociacion y uso

Las identidades nulas con `d=0` y el oraculo de las dosis positivas deben pasar
en todas las celdas pertinentes con error maximo `1e-10`. El auditor debe
reproducir \(|\phi_{oraculo}|\) con error maximo `1e-12`, mantener el orden de
asociacion y satisfacer \(S_{abs}=|\phi_{oraculo}|d\) con error maximo `1e-10`
en las 30 repeticiones. La unica puerta empirica de ranking exige que, con
`q=0.95,d=2`, el proxy quede entre los tres primeros bloques no protegidos en
al menos 27 de las 30 repeticiones.

### H3. Respuesta a dosis

Para cada q y semilla, el efecto oraculo debe ser exactamente
`[0, 0.5, 1, 2]`. El cambio medio de probabilidad, la tasa de decisiones que
cambian y \(S_{abs}\) no deben disminuir. La correlacion de Spearman entre dosis
y cambio de probabilidad debe ser al menos `0.999999`. Las identidades pasan
30/30; las magnitudes empiricas, al menos 27/30 para cada q.

### H4. Reproduccion por una ruta de calculo separada

Un calculo que no importe el modulo de equidad del auditor reconstruira matrices
de confusion y tasas ponderadas en CA-test, TX, IN y NY. Los conteos deben ser
identicos, las sumas y tasas deben diferir como maximo `1e-10`, y la mascara de
metricas indefinidas debe coincidir exactamente. Es una comprobacion interna
entre dos implementaciones separadamente codificadas, no una validacion externa.

### Resultado global

El estudio obtiene `CONFIRMATORY_PASS` solo si la integridad del protocolo y
H1-H4 pasan simultaneamente. Una condicion ausente es un fallo. El coste se
etiqueta separadamente como `PRACTICAL_PASS` o `PRACTICAL_FAIL`, porque depende
de la maquina y no cambia la fidelidad cientifica.

## Por que 30 repeticiones

La puerta empirica `27/30` se fijo prospectivamente. Bajo un modelo binomial de
repeticiones independientes y una probabilidad real de exito de como maximo
0,75, la probabilidad de alcanzar esa puerta es 0,03745. Si la fiabilidad real
es 0,95, la potencia calculada es 0,93923. Con exactamente 27 exitos, el limite
inferior Clopper-Pearson unilateral del 95 % es 0,7614.

Las identidades algebraicas no dependen de potencia estadistica y por eso se
exigen en 30/30. Las 30 repeticiones miden robustez frente a inicializacion y
generacion del proxy, no convierten las personas ACS en observaciones
independientes adicionales. Como comparten las mismas filas de evaluacion, el
calculo binomial es una calibracion de fiabilidad bajo ese supuesto, no una
garantia inferencial formal de error tipo I.

## Auditoria natural y limites de soporte

Las redes base se evaluan sin proxy sintetico en CA-test, TX, IN y NY. Se
publicaran perdida, AUC, Brier, accuracy y seleccion ponderadas, ademas de tasas
por `SEX`, `RAC1P` e intersecciones. Tambien se resumiran intervenciones por
bloques validos, Jacobianos locales, IG exactos, certificados de region y
estabilidad de rankings. El camino recto de IG entre dos categorias atraviesa
combinaciones one-hot intermedias que no describen una persona real; se informa
como identidad matematica del modelo, no como intervencion factible. Las
intervenciones funcionales categoricas sustituyen siempre el bloque completo.

Una tasa de grupo se marca `NA` si no alcanza los soportes preregistrados:

- 100 filas no ponderadas;
- \(n_{eff}\geq50\);
- 25 casos del denominador pertinente.

La fila y el grupo no se eliminan ni se fusionan. Estas salidas son descriptivas
y no intervienen en `CONFIRMATORY_PASS`.

## Exclusiones y fallos

Solo se excluyen las personas fuera del filtro ACSIncome. No hay poda de
outliers, seleccion de estados, sustitucion de semillas ni eliminacion post hoc.
Identificadores ausentes o duplicados, pesos invalidos, codigos fuera del
diccionario, fuentes cambiadas, operaciones no deterministas o modelos
incompatibles producen un fallo documentado. Los grupos pequenos se conservan
con sus soportes y metricas `NA`.

## Publicacion sin redistribuir personas

Folktables indica que sus tareas ACS deben regenerarse desde la fuente y que
los datos estan sujetos a los terminos de Census. Por eso no se publicaran:

- filas ACS crudas o filtradas;
- identificadores de persona u hogar;
- matrices de variables o etiquetas;
- predicciones o explicaciones por fila enlazables;
- vectores de asignacion del proxy.

El deposito publicara codigo de recuperacion, URL oficiales, hashes, algoritmo
de particion, manifiestos, resultados agregados, tablas de puertas, figuras,
informes y entorno. Los checkpoints solo se incluiran despues de una revision
documentada de privacidad/memorizacion y de terminos; de lo contrario se
publicaran sus hashes y la receta reproducible.

El codigo copiado de Folktables conserva su licencia MIT. El material original
del proyecto, las tablas agregadas y los informes se publicaran bajo
`CC0-1.0`, sin relicenciar contenido de terceros. Se citaran el U.S. Census
Bureau, ACS 2018 1-year PUMS, y Ding, Hardt, Miller y Schmidt, *Retiring Adult:
New Datasets for Fair Machine Learning*, NeurIPS 2021.

El nuevo deposito se enlazara como `IsSupplementTo` del registro existente
[`10.5281/zenodo.21533619`](https://doi.org/10.5281/zenodo.21533619), solicitando
la relacion reciproca `IsSupplementedBy`. Es un complemento confirmatorio: no
reemplaza ese objeto ni se considera automaticamente una nueva version suya.

La secuencia de deposito sera:

1. preregistro con protocolo, commit, entorno y hashes, antes de desbloquear
   test;
2. ejecucion unica y preservacion tanto de exitos como de fallos;
3. deposito de resultados enlazado bidireccionalmente con el preregistro;
4. publicacion de `CONFIRMATORY_PASS`, `CONFIRMATORY_FAIL` o
   `PROTOCOL_INVALIDATED` de forma visible.

## Condiciones de congelación y comienzo de la ejecución

Antes de asignar `FROZEN_PREREGISTERED` se completaron:

- codigo de ingestion con bloqueo de splits y registro append-only;
- codigo completo de entrenamiento, inyeccion, analisis y reproduccion de
  metricas por una ruta separadamente codificada;
- pruebas sinteticas del algoritmo de particion y del bloqueo de acceso;
- lock de dependencias y manifiesto del entorno;
- la validación sintética a escala confirmatoria, con todas las puertas y rutas
  de fallo verificadas;
- la declaración literal del autor de no acceso previo a evaluación.

El commit, la etiqueta, los SHA-256 y la fecha/DOI autoritativos se resuelven
mediante el compromiso y el manifiesto externo para evitar ciclos de hash. La
ingestión ciega solo puede comenzar después de que Zenodo publique los siete
adjuntos registrados y el verificador confirme por API HTTPS su identidad byte
a byte.
