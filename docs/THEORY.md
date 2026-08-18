# Base matemática de la conversión exacta MLP ↔ KAN

## 1. Alcance y notación

Sea una MLP con \(L\) capas afines, activación ReLU entre capas y salida
lineal:

\[
h_0(x)=x,\qquad
z_\ell(x)=W_\ell h_{\ell-1}(x)+b_\ell,
\]

\[
h_\ell(x)=\operatorname{ReLU}(z_\ell(x)),
\quad 1\leq \ell<L,
\qquad
f(x)=z_L(x).
\]

El compilador actual admite exactamente una secuencia PyTorch

```text
Linear, ReLU, Linear, ReLU, ..., Linear
```

sin normalización, conexiones residuales, convoluciones ni otras
activaciones.

Cada arista de la KAN lineal a trozos se representa en forma de bisagras:

\[
\phi_{\ell ji}(t)
=s_{\ell ji}t+
\sum_{r=1}^{R_{\ell ji}}
c_{\ell jir}\operatorname{ReLU}(t-\tau_{\ell jir}),
\]

y cada nodo suma sus aristas más un único sesgo:

\[
K_{\ell j}(u)
=b_{\ell j}+\sum_i\phi_{\ell ji}(u_i).
\]

Los términos constantes se almacenan en el sesgo del nodo. Repartir una
misma constante entre varias aristas no es identificable a partir de la
función.

## 2. Conversión MLP → KAN

### Teorema 1. Equivalencia funcional

Para toda MLP del alcance anterior existe una KAN lineal a trozos con las
mismas anchuras que representa exactamente la misma función en aritmética
real.

### Construcción

En la primera capa se usan aristas lineales:

\[
\phi_{1ji}(t)=W_{1ji}t.
\]

En las capas posteriores, cada arista absorbe la ReLU que precede a su capa
afín:

\[
\phi_{\ell ji}(t)
=W_{\ell ji}\operatorname{ReLU}(t),
\qquad 2\leq\ell\leq L.
\]

Esto corresponde a una bisagra en \(\tau=0\), pendiente base cero y
coeficiente de bisagra \(W_{\ell ji}\). Los sesgos de nodo son los sesgos de
las capas lineales originales.

### Demostración

La primera salida KAN es

\[
K_1(x)=W_1x+b_1=z_1(x).
\]

Supóngase que \(K_{\ell-1}(x)=z_{\ell-1}(x)\). Entonces

\[
\begin{aligned}
K_\ell(K_{\ell-1}(x))
&=b_\ell+
\sum_i W_{\ell ji}
\operatorname{ReLU}(K_{\ell-1,i}(x))\\
&=b_\ell+
\sum_i W_{\ell ji}
\operatorname{ReLU}(z_{\ell-1,i}(x))\\
&=z_\ell(x).
\end{aligned}
\]

Por inducción, \(K(x)=f(x)\) para todo \(x\). La construcción no utiliza
datos, ajuste ni reentrenamiento.

### Coste

La KAN canónica conserva las anchuras de la MLP. La primera capa no necesita
bisagras y cada arista de las capas restantes necesita una bisagra en cero.
El número de coeficientes almacenados y el tiempo de conversión son lineales
en el número de parámetros de la MLP.

## 3. Round-trip canónico KAN → MLP

Una KAN producida directamente por la construcción anterior es canónica si:

1. su primera capa no contiene bisagras;
2. las capas posteriores tienen pendiente base cero;
3. todas sus bisagras están en cero;
4. hay una bisagra por arista;
5. se conserva si cada capa fuente tenía o no sesgo.

### Teorema 2. Recuperación estructural

Al decodificar una KAN canónica se recuperan las capas, formas, pesos, sesgos
y ausencia o presencia de sesgo de la MLP fuente.

La demostración es inmediata: en la primera capa se lee `base_slopes` como
\(W_1\); en cada capa posterior se lee el coeficiente de la única bisagra
como \(W_\ell\); y se copian los sesgos. En la implementación, el round-trip
se exige tensor a tensor con `torch.equal`.

Esta igualdad estructural no implica igualdad bit a bit entre dos rutas de
evaluación en coma flotante. La KAN y la MLP pueden sumar los mismos términos
en órdenes diferentes.

## 4. Conversión de una KAN general a una MLP ReLU

Para una arista general,

\[
\phi(t)=st+\sum_r c_r\operatorname{ReLU}(t-\tau_r),
\]

el término lineal se expresa mediante

\[
t=\operatorname{ReLU}(t)-\operatorname{ReLU}(-t).
\]

Por tanto, una capa oculta puede calcular:

- \(\operatorname{ReLU}(t_i-\tau)\) para cada bisagra no nula;
- \(\operatorname{ReLU}(t_i)\) y \(\operatorname{ReLU}(-t_i)\) cuando se
  necesita una pendiente lineal;
- una capa lineal posterior que recombina esas características con
  coeficientes \(c_r\), \(s\) y \(-s\).

Las características idénticas se pueden compartir entre varias salidas. Las
capas lineales adyacentes resultantes se pueden componer. La construcción es
globalmente exacta, aunque puede ampliar la anchura.

La representación de \(t\) mediante dos ReLU introduce un quiebro
computacional artificial en \(t=0\). La función sigue siendo lineal, pero la
convención de subgradiente de `autograd` puede diferir exactamente en ese
hiperplano.

## 5. Mapa afín local

Fijado un punto \(x\), una arista tiene pendiente local

\[
\alpha_{\ell ji}(x)
=s_{\ell ji}
+\sum_{r:\,h_{\ell-1,i}(x)>\tau_{\ell jir}}
c_{\ell jir}
\]

e intercepto local

\[
\delta_{\ell ji}(x)
=-\sum_{r:\,h_{\ell-1,i}(x)>\tau_{\ell jir}}
c_{\ell jir}\tau_{\ell jir}.
\]

Sea \(S_\ell(x)\) la matriz de pendientes \(\alpha_{\ell ji}(x)\) y

\[
d_{\ell j}(x)
=b_{\ell j}+\sum_i\delta_{\ell ji}(x).
\]

Partiendo de \(A_0=I\) y \(a_0=0\), se propaga

\[
A_\ell=S_\ell A_{\ell-1},
\qquad
a_\ell=S_\ell a_{\ell-1}+d_\ell.
\]

Mientras no cambie ninguna bisagra activa,

\[
K(y)=A_Ly+a_L.
\]

La fila de \(A_L\) correspondiente a una salida escalar es su Jacobiano
local exacto.

Para un baseline \(\bar x\), la explicación implementada escribe

\[
g(x)=r_x+J_g(x)(x-\bar x),
\qquad
r_x=g(x)-J_g(x)(x-\bar x).
\]

Esta igualdad es local. Si el segmento entre \(\bar x\) y \(x\) atraviesa
fronteras, \(r_x\) no tiene por qué coincidir con \(g(\bar x)\). Además,
definir el residual de esta forma hace que la reconstrucción en el propio
punto sea una comprobación interna; la validación independiente requiere
comparar Jacobianos y evaluar otros puntos dentro de la región certificada.

## 6. Certificado de región afín

Dentro del patrón de actividad seleccionado en \(x\), la entrada de una
bisagra de la capa \(\ell\) es afín en el espacio original:

\[
h_{\ell-1,i}(y)=a_{\ell i}^{\mathsf T}y+c_{\ell i}.
\]

Para un umbral \(\tau\), se introduce una desigualdad firmada:

\[
\sigma_{\ell i\tau}
\left(a_{\ell i}^{\mathsf T}y+c_{\ell i}-\tau\right)\geq0,
\]

donde \(\sigma=+1\) si la bisagra está activa en \(x\), y \(\sigma=-1\) en
caso contrario. La intersección de todas estas desigualdades define un
poliedro \(P_x\). En todo \(P_x\), el patrón usado para construir
\(A_L,a_L\) sigue siendo válido y, por tanto,

\[
K(y)=A_Ly+a_L,\qquad y\in P_x.
\]

Umbrales coincidentes de una misma entrada se combinan. Si todos sus
coeficientes efectivos se cancelan exactamente, esa frontera se omite. El
certificado es seguro, pero no tiene por qué ser la región funcional afín
conectada más grande: cancelaciones entre caminos posteriores pueden hacer
que la función no cambie al atravesar una frontera de activación.

### Radio certificado

Escribamos las restricciones como

\[
N_m^{\mathsf T}y+d_m\geq0
\]

y su holgura en \(x\) como

\[
\gamma_m=N_m^{\mathsf T}x+d_m.
\]

Para una norma primal \(p\) y su norma dual \(q\), la distancia desde \(x\)
al hiperplano \(m\) es

\[
\rho_{p,m}(x)=\frac{\gamma_m}{\lVert N_m\rVert_q}.
\]

El mayor balón centrado en \(x\) que queda certificado dentro de \(P_x\) es

\[
\rho_p(x)=
\min_{m:\lVert N_m\rVert_q>0}
\frac{\gamma_m}{\lVert N_m\rVert_q}.
\]

Las dualidades usadas son

\[
1\leftrightarrow\infty,\qquad
2\leftrightarrow2,\qquad
\infty\leftrightarrow1.
\]

Una normal nula con holgura no negativa no limita el radio. Si no hay
restricciones efectivas, el radio es infinito. Una restricción constante
incompatible invalidaría el certificado; el punto fuente no puede producir
ese caso si la construcción es correcta.

En un quiebro se adopta la convención de PyTorch: la bisagra se considera
inactiva y su derivada es cero. La función afín continúa siendo válida sobre
la cara, aunque otra representación equivalente pueda escoger un
subgradiente distinto.

## 7. Coordenadas normalizadas

Si el modelo recibe

\[
u=(x-m)\oslash r,
\]

la equivalencia MLP–KAN se certifica en coordenadas \(u\). Los Jacobianos se
transportan mediante

\[
J_x g(T(x))=J_u g(u)\operatorname{diag}(1/r).
\]

Para comparar el Jacobiano aprendido con un coeficiente generativo
\(\beta^{(x)}\) definido en coordenadas originales:

\[
\beta^{(u)}=\beta^{(x)}\odot r.
\]

Comparar \(J_u\) directamente con \(\beta^{(x)}\) mezclaría sistemas de
coordenadas.

## 8. Integrated Gradients exactos por restricción lineal

Sea el camino recto entre un baseline \(x_0\) y una entrada \(x\):

\[
\gamma(t)=x_0+t\,d,\qquad d=x-x_0,\qquad t\in[0,1].
\]

La implementación sigue la idea `ExactLine` de Sotoudeh y Thakur (2019):
restringe la red completa a esa línea y construye una partición finita

\[
0=t_0<t_1<\cdots<t_S=1
\]

tal que la red es afín en el interior de cada intervalo. No se infiere la
partición comparando únicamente los signos en los extremos: una neurona
profunda puede cruzar cero varias veces aunque empiece y termine con el mismo
signo.

En cada intervalo se conserva una representación

\[
h(\gamma(t))=p\,t+q
\]

y su Jacobiano ambiental \(G=\partial h/\partial x\). Al inicio,

\[
p=d,\qquad q=x_0,\qquad G=I.
\]

Una capa afín \(z=Wh+b\) se propaga exactamente como

\[
p_z=Wp,\qquad q_z=Wq+b,\qquad G_z=WG.
\]

Para cada componente con \(p_{z,j}\ne0\), se calcula la raíz

\[
r_j=-q_{z,j}/p_{z,j}.
\]

Todas las raíces estrictamente interiores se ordenan y los cruces coincidentes
se convierten en un único corte. En cada subintervalo se toma un punto
interior y se fija la máscara diagonal \(D\) de ReLU; entonces

\[
p'=Dp_z,\qquad q'=Dq_z,\qquad G'=DG_z.
\]

El procedimiento se repite capa a capa. Una preactivación profunda puede así
crear varios cortes sobre distintos intervalos heredados.

En el intervalo \(s\), el Jacobiano de la salida seleccionada es constante,
\(J_s\). El coeficiente medio de camino y los IG se obtienen sin cuadratura:

\[
\bar J=\sum_{s=1}^{S}(t_s-t_{s-1})J_s,
\qquad
\operatorname{IG}(x;x_0)=d\odot\bar J.
\]

### Completitud

Dentro de cada intervalo se mantiene el invariante \(p=Gd\). Por tanto,

\[
\begin{aligned}
\sum_i \operatorname{IG}_i
&=\sum_s(t_s-t_{s-1})J_s d\\
&=\sum_s\left[
g(\gamma(t_s))-g(\gamma(t_{s-1}))
\right]\\
&=g(x)-g(x_0).
\end{aligned}
\]

El software comprueba esta igualdad contra evaluaciones `forward`
independientes; no corrige posteriormente las atribuciones para forzarla.

### Quiebros y casos degenerados

Los cruces aislados y los cruces en \(t=0\) o \(t=1\) tienen medida cero y la
integral no depende del subgradiente elegido exactamente en esos puntos. En
cambio, si \(p_{z,j}=q_{z,j}=0\) durante un intervalo de longitud positiva, el
camino discurre sobre una frontera ReLU y el gradiente ambiental ordinario no
es único en un conjunto de medida positiva.

La ruta estricta `boundary_policy="raise"` rechaza ese caso. La opción
explícita `"zero"` aplica la convención de PyTorch
\(\operatorname{ReLU}'(0)=0\) y registra cuántos pares
neurona–intervalo están afectados. Esa convención conserva completitud, pero
no autoriza a afirmar unicidad ni invariancia de implementación. Si
\(x=x_0\), los IG son exactamente cero y se conserva el diagnóstico de
frontera.

“Exacto” significa aquí integración analítica de todos los intervalos
calculados en el `dtype` de trabajo, no aritmética real simbólica. Existe
además un límite explícito `max_intervals`: si la partición lo supera, la
ejecución falla y no sustituye silenciosamente el resultado por cuadratura.
Si \(S_\ell\) es el número de intervalos tras una capa oculta de anchura
\(n_\ell\),

\[
S_\ell\leq S_{\ell-1}(n_\ell+1),
\]

de modo que el peor caso puede crecer multiplicativamente con profundidad y
anchura.

La enumeración lineal y su aplicación a IG tienen precedente directo en
[*Computing Linear Restrictions of Neural
Networks*](https://proceedings.neurips.cc/paper/2019/hash/908075ea2c025c335f4865f7db427062-Abstract.html).
La aportación evaluada en este proyecto es integrarla en el compilador
MLP↔KAN, contrastar ambas representaciones, hacer auditables los casos
degenerados y combinarla con certificados y controles metamórficos.

## 9. No identificabilidad de las explicaciones internas

La equivalencia funcional no identifica de forma única neuronas, aristas ni
masa interna.

### Permutación

Para dos capas ocultas y matrices de permutación \(P_1,P_2\):

\[
W'_1=P_1W_1,\quad b'_1=P_1b_1,
\]

\[
W'_2=P_2W_2P_1^{\mathsf T},\quad b'_2=P_2b_2,
\]

\[
W'_3=W_3P_2^{\mathsf T}.
\]

La función no cambia. Una diferencia que desaparece al aplicar el mapa de
linaje solo era un renombrado, no dependencia explicativa.

### Reescalado positivo

Para diagonales \(D_1,D_2\) con elementos estrictamente positivos:

\[
W'_1=D_1W_1,\quad b'_1=D_1b_1,
\]

\[
W'_2=D_2W_2D_1^{-1},\quad b'_2=D_2b_2,
\]

\[
W'_3=W_3D_2^{-1}.
\]

Como \(\operatorname{ReLU}(ct)=c\operatorname{ReLU}(t)\) para \(c>0\), la
función y su explicación en variables de entrada no cambian. Sin embargo, un
perfil bruto de activaciones o contribuciones de arista sí puede cambiar.

### Otras equivalencias

También preservan la función:

- duplicar una unidad y repartir sus pesos salientes;
- añadir unidades con peso saliente cero;
- añadir dos caminos idénticos con pesos salientes opuestos;
- redistribuir constantes entre aristas de un mismo nodo.

Por tanto, una explicación interna debe declarar su representación y probar
su invariancia o reconocer explícitamente su dependencia.

Un control más funcional pondera cada valor de arista por el adjunto de su
nodo destino:

\[
q^{\mathrm{out}}_{\ell ji}(x)=
\frac{\partial g}{\partial h_{\ell j}}
\phi_{\ell ji}(h_{\ell-1,i}).
\]

Tras alinear permutaciones, este producto es invariante al reescalado positivo:
el valor de arista adquiere un factor \(c\) y el adjunto el factor
\(c^{-1}\). Esto no demuestra unicidad frente a duplicaciones o caminos
cancelados.

## 10. Qué aporta y qué no aporta la conversión

La existencia de relaciones entre redes ReLU y KAN lineales a trozos no es
una afirmación de novedad del proyecto. El trabajo relacionado incluye:

- Schoots, Villani y uit de Bos (2025),
  [*Relating Piecewise Linear Kolmogorov Arnold Networks to ReLU
  Networks*](https://proceedings.mlr.press/v258/schoots25a.html);
- Sotoudeh y Thakur (2019),
  [*Computing Linear Restrictions of Neural
  Networks*](https://proceedings.neurips.cc/paper/2019/hash/908075ea2c025c335f4865f7db427062-Abstract.html);
- Sundararajan, Taly y Yan (2017),
  [*Axiomatic Attribution for Deep
  Networks*](https://proceedings.mlr.press/v70/sundararajan17a.html).

La contribución que se somete a prueba es una metodología auditable sobre
redes públicas preentrenadas:

1. conversión bidireccional ejecutable;
2. recuperación estructural exacta para la forma canónica;
3. explicaciones locales y certificados verificables;
4. separación entre error de conversión y error del método explicativo;
5. controles metamórficos para detectar dependencia de parametrización.

La conversión por sí sola no hace que la KAN sea más sencilla, causal,
semántica, justa ni comprensible para una persona.

## 11. Obligaciones de prueba y trabajo pendiente

Una afirmación de equivalencia debe distinguir:

- la demostración global en aritmética real;
- la recuperación tensor a tensor del round-trip;
- el error numérico en coma flotante;
- la igualdad diferencial fuera de quiebros;
- la convención usada exactamente en un quiebro.

El certificado debe comprobarse con puntos interiores distintos del punto que
lo define y con la dirección de la frontera más cercana. Un fallo interior
invalida el certificado; que un punto exterior conserve el mismo mapa afín no
lo invalida.

La restricción lineal profunda ya enumera los intervalos, integra sus
Jacobianos, agrupa cruces coincidentes, detecta segmentos sobre fronteras y
se contrasta con una fórmula cerrada independiente para una capa oculta,
autograd con Gauss–Legendre y la representación KAN equivalente. Las pruebas
incluyen una neurona profunda que cruza cero cuatro veces aunque sus signos
inicial y final coincidan.

Esto elimina el bloqueo técnico de IG profundo. No convierte el piloto en
confirmatorio: todavía deben congelarse el protocolo, el commit, los
manifiestos y los conjuntos de evaluación antes de una ejecución
preregistrada. También quedan pendientes los controles de duplicación,
unidades muertas y caminos cancelados para delimitar la invariancia de
explicaciones internas.
