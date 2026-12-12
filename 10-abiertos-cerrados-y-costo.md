---
titulo: "Modelos abiertos y cerrados, tamaños, cuantización y costo"
curso: "Modelos de IA"
posicion: "Capítulo 10 de 10"
url: https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Modelos abiertos y cerrados, tamaños, cuantización y costo

*Elegir un modelo no es elegir el que encabeza la tabla: es elegir cuánto control quieres, cuánta memoria tienes, cuánto puedes esperar y cuánto puedes pagar por cada token. Este capítulo hace las cuentas por dentro: cuánto ocupa un modelo, qué se pierde al guardarlo con menos bits, cómo una mezcla de expertos tiene muchos parámetros y usa pocos, y por qué la velocidad depende más de la memoria que del cálculo.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html.

## Cerrados por API y abiertos con sus pesos: qué gana y qué pierde cada uno

Llegaste al final del recorrido. «¿De qué color es el cielo?» ya se tokenizó, se volvió vectores, pasó por las capas de atención, salió muestreada token por token como «El cielo es azul.» y, en el capítulo anterior, aprendiste a medir qué tan bien responde un modelo. Queda la decisión práctica: **qué modelo usar, dónde correrlo y cuánto cuesta**.

> **Imagínalo así.** Para moverte por la ciudad puedes tomar un taxi o comprar un carro. El taxi no te pide mantenimiento ni estacionamiento, siempre es un modelo reciente y pagas por kilómetro; pero no eliges la ruta del conductor, el precio lo fija otro y un día la empresa puede retirar el servicio. El carro propio cuesta aunque esté parado, lo mantienes tú y envejece; a cambio, lo usas a cualquier hora, lo modificas y nadie sabe a dónde vas. Si viajas poco, el taxi gana; si viajas todo el día, el carro.

Un **modelo cerrado** (*closed model*, o propietario) solo se usa a través de la **API** (*Application Programming Interface*, interfaz de programación) de quien lo entrenó: tu programa envía el texto por la red y recibe la respuesta, sin ver nunca los pesos. Un **modelo de pesos abiertos** (*open-weight model*) publica sus **pesos** (*weights*), los millones o miles de millones de números que aprendió en el entrenamiento, para que cualquiera los descargue y los corra en su propio equipo.

|  | Cerrado por API | Abierto con sus pesos |
|---|---|---|
| Calidad en la frontera | Suele estar al frente | Detrás, a una distancia que se ha acortado a meses |
| Cómo se paga | Por token, sin costo fijo | Por el equipo (GPU, servidor), lo uses o no |
| Datos | Salen hacia el proveedor, según su contrato | Pueden no salir nunca de tu red |
| Personalizar | Lo que permita la API | Ajuste fino, cuantización, destilación, lo que quieras |
| Estabilidad | El proveedor actualiza o retira versiones | La versión que descargaste no cambia |
| Operación | Nada que mantener | Servidores, monitoreo, actualizaciones: todo tuyo |

La distancia entre los mejores abiertos y los mejores cerrados cambia rápido: un análisis de [Epoch AI](https://epoch.ai/blog/open-models-report) de 2024 la estimaba en alrededor de un año, y en 2025 y 2026 varios modelos abiertos quedaron muy cerca de la frontera en muchas tareas. Para decidir, vale lo del capítulo anterior: medir los candidatos en tu caso.

Una aclaración: **pesos abiertos no es lo mismo que código abierto** (*open source*). La definición de la Open Source Initiative (octubre de 2024) pide además el código de entrenamiento y suficiente información sobre los datos para reproducir el modelo. La mayoría de los «abiertos» publican solo los pesos; unos pocos, como la familia OLMo, también los datos y el código.

## Licencias de modelos abiertos

Que los pesos se puedan descargar no significa que puedas hacer cualquier cosa con ellos. Cada modelo trae una **licencia** (*license*) que dice qué está permitido, y las hay de tres tipos:

- **Licencias permisivas de software**, como Apache 2.0 o MIT: permiten uso comercial, modificar y redistribuir, con la obligación de conservar el aviso de la licencia. Varios modelos de Mistral, de Qwen y de DeepSeek se publicaron así (cada modelo de una familia puede tener su propia licencia: hay que mirar la del tamaño exacto que usas).
- **Licencias comunitarias propias** del laboratorio, como la de Llama o los términos de Gemma: permiten uso comercial, pero con condiciones. La de Llama, por ejemplo, exige una licencia aparte a quien supere 700 millones de usuarios mensuales, pide mencionar que el producto está construido con Llama e incluye una política de usos prohibidos.
- **Licencias no comerciales o de investigación**: sirven para probar y estudiar, no para un producto.

Antes de elegir un modelo abierto para un producto, revisa cinco puntos en su licencia: **uso comercial**, **límites por tamaño de la empresa o número de usuarios**, **usos prohibidos**, **si puedes usar sus salidas para entrenar otros modelos** y **qué obligaciones de atribución o de nombre** tienen los modelos derivados. La licencia viene en el archivo `LICENSE` del repositorio de pesos y en la ficha del modelo (*model card*). Las preguntas legales de fondo (derechos de autor de los datos con que se entrenó) están en [IA responsable](https://aaramirez.github.io/ia-responsable/temario.html).

## Parámetros y memoria: cuánto ocupa un modelo

La primera cuenta para elegir es si el modelo **cabe**. La regla es simple: cada parámetro es un número, y cada número ocupa una cantidad fija de bits.

**memoria de los pesos = parámetros × bits por parámetro ÷ 8**

Empecemos por Colibrí: 32 tokens, vectores de 4 números, 2 capas con 2 cabezas de 2 dimensiones y un contexto de 16 tokens. Su tabla de embeddings tiene 32 × 4 = 128 números, y la capa de salida reutiliza esa misma tabla. Cada capa suma 64 en la atención (las matrices de consultas, claves, valores y salida, de 4 × 4) y, si su red densa tiene 16 neuronas, como es costumbre (cuatro veces la dimensión), 128 más, junto con unos pocos de normalización. En total, unos 530 parámetros: en 16 bits, poco más de 1 KB; en 4 bits, unos 300 bytes. Un modelo de 8.000 millones de parámetros (8B, de *billion*, mil millones en inglés) guardado en 16 bits, que son 2 bytes, ocupa 8 × 2 = **16 GB**: la misma cuenta, con quince millones de veces más números. Ese es el formato en que se entrenan y se publican casi todos: **BF16** (*brain floating point*), un número de 16 bits que guarda el mismo rango que uno de 32 bits con menos precisión.

Pero los pesos no son lo único en la memoria. Recuerda la **caché de claves y valores** (*KV cache*) del capítulo 6: para no recalcular la atención de todo el texto anterior en cada token nuevo, el modelo guarda las claves y los valores de cada token, en cada capa. Su tamaño crece con el contexto:

**caché KV = 2 (clave y valor) × capas × cabezas de clave y valor × dimensión por cabeza × bytes × tokens**

Con los números públicos de Llama 3 8B (32 capas, 8 cabezas de clave y valor, 128 dimensiones por cabeza) y 2 bytes por número, cada token ocupa 2 × 32 × 8 × 128 × 2 = 131.072 bytes, es decir, **128 KB por token**. Un contexto de 8.000 tokens suma 1 GB; uno de 128.000 tokens, 16 GB: tanto como el modelo entero. Y la caché es **por conversación**: si el servidor atiende a 10 personas a la vez, son 10 cachés.

> **Imagínalo así.** Los pesos son la biblioteca de un abogado: ocupan los mismos estantes atienda a uno o a cien clientes. La caché KV es el escritorio con los papeles de cada caso abierto: crece con cada página que el cliente trae, y hay un escritorio por cliente. Una oficina se queda sin espacio por los escritorios mucho antes que por la biblioteca.

Por eso los modelos actuales usan **atención con consultas agrupadas** (*grouped-query attention*, GQA): en Llama 3 8B, 32 cabezas de consulta comparten 8 de clave y valor, y la caché ocupa cuatro veces menos.

*Diagrama: **Lo que tiene que caber en la memoria.** Cada barra es el mismo modelo de 8B en una configuración distinta: los pesos (violeta) en 16, 8 y unos 4,8 bits, la caché KV (azul) de un contexto de 8.000 o de 128.000 tokens y un margen de trabajo. Las líneas verticales marcan la memoria típica de un teléfono, una portátil y una GPU de escritorio. Se lee buscando dónde termina cada barra: lo que pasa una línea no cabe en ese equipo. Fíjate en la segunda fila: con un contexto largo, la caché pesa tanto como el modelo.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-diagrama-1))

Entrenar pide mucho más: con los gradientes y el estado del optimizador Adam, unos 16 bytes por parámetro, o 128 GB para el mismo modelo de 8B. Por eso atrae LoRA, del capítulo 5.

> **Laboratorio interactivo: La calculadora de memoria y costo**
>
> Elige un modelo de arquitectura pública (uno es una mezcla de expertos), la precisión de los pesos y de la caché, el equipo, el contexto y cuántas conversaciones atiende a la vez. Mira la barra de memoria contra la del equipo, cuántos equipos hacen falta, los tokens por segundo que permite su ancho de banda y el costo por millón de tokens según el precio por hora y las horas con trabajo.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-lab-1

### Práctica (en la terminal): Calcula la memoria de un modelo real desde su configuración

Todo modelo publicado en Hugging Face trae un archivo `config.json` con su arquitectura. Este script lo descarga (es público y no pide cuenta) y calcula los pesos y la caché KV. Solo usa la biblioteca estándar de Python.

```
import json, urllib.request

URL = "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/config.json"
c = json.load(urllib.request.urlopen(URL))

capas = c["num_hidden_layers"]
cabezas_kv = c["num_key_value_heads"]
dim_cabeza = c["hidden_size"] // c["num_attention_heads"]
print("capas:", capas, "| cabezas KV:", cabezas_kv, "| dimensión por cabeza:", dim_cabeza)
print("contexto máximo:", c["max_position_embeddings"], "tokens")

params = 7.6e9  # dato de la ficha del modelo
for bits in (16, 8, 4):
    print(f"pesos en {bits} bits: {params * bits / 8 / 1e9:.1f} GB")

por_token = 2 * capas * cabezas_kv * dim_cabeza * 2  # bytes, en 16 bits
print(f"caché KV: {por_token / 1024:.0f} KB por token")
for tokens in (4096, 32768):
    print(f"  {tokens} tokens: {por_token * tokens / 1024**3:.2f} GB")
```

Guárdalo como `memoria.py` y córrelo:

```
# Windows
python memoria.py

# macOS y Linux
python3 memoria.py
```

1. Compara la caché por token con los 128 KB de Llama 3 8B del texto.
2. Cambia la URL por la de otro modelo público (en su página, pestaña *Files*, abre `config.json` y copia el enlace) y ajusta `params` con el dato de su ficha.
3. Si tienes Ollama con el modelo del capítulo 1, corre `ollama show llama3.2:1b` y mira su arquitectura, su contexto y su cuantización.

**Qué observar:** este modelo tiene 28 capas pero solo 4 cabezas de clave y valor, así que su caché ocupa 56 KB por token, menos de la mitad que la de Llama 3 8B aunque los dos tengan un tamaño parecido. La arquitectura, no solo el número de parámetros, decide cuánta memoria pide un contexto largo.

## Cuantización: de 16 a 8 y 4 bits

Si el modelo no cabe, la herramienta principal es la **cuantización** (*quantization*): guardar cada peso con menos bits. En lugar de un número de 16 bits con miles de valores posibles, se guarda un entero de 8 bits (256 valores) o de 4 bits (solo 16 valores), y una **escala** (*scale*) que dice cuánto vale cada escalón.

> **Imagínalo así.** Una paleta de pintura con miles de tonos frente a una caja de 16 lápices de colores. Con 16 lápices bien elegidos, un retrato se reconoce perfectamente; lo que se pierde son los degradados finos. Y si el dibujo tiene un solo punto de un color muy extremo, desperdiciar un lápiz en él deja menos lápices para todo lo demás.

La receta más simple, la **cuantización por máximo absoluto** (*absmax*), funciona así para 8 bits: se busca el peso de mayor valor absoluto del grupo, se define la escala como ese máximo dividido entre 127, y cada peso se guarda como el entero más cercano a peso ÷ escala. Si el máximo es 0,8, la escala es 0,0063; el peso 0,31 se guarda como 49, y al volver da 0,3087: un error de 0,0013. Con 4 bits solo hay enteros de −7 a 7, la escala es 0,8 ÷ 7 = 0,114, y el mismo peso se guarda como 3 y vuelve como 0,343: un error 25 veces mayor.

*Diagrama: **Redondear pesos a una escalera.** Arriba, doce pesos de un bloque como puntos sobre una recta; el mayor, 0,8, fija la escala. En 8 bits hay 255 escalones y cada peso queda casi en su lugar. En 4 bits hay 15 escalones de 0,114: cada peso (círculo vacío) se corre al escalón más cercano (punto rojo), y la flecha es su error. Abajo, el mismo bloque con un valor atípico de 3,2: la escala se estira a 0,457 y los doce pesos se amontonan en cuatro escalones, con un error cuatro veces mayor. Partir los pesos en bloques chicos, cada uno con su escala, encierra el daño del atípico en su bloque.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-diagrama-2))

El enemigo de la cuantización son los **valores atípicos** (*outliers*): unos pocos pesos o activaciones mucho más grandes que el resto. Un estudio de 2022 ([LLM.int8()](https://arxiv.org/abs/2208.07339)) mostró que en los modelos de más de unos 6.700 millones de parámetros aparecen dimensiones con activaciones enormes que arruinan una cuantización ingenua. Las soluciones que se usan hoy combinan tres ideas:

- **Bloques** (*block-wise quantization*): en lugar de una escala para toda una matriz, una escala por cada bloque de 32 o 64 pesos. El atípico solo estira la escala de su bloque. Es lo que hace el formato **GGUF** de llama.cpp, el que usa Ollama: su variante Q4_0 guarda bloques de 32 pesos de 4 bits con una escala de 16 bits, unos 4,5 bits por peso en total.
- **Cuantizar mirando los datos**: métodos como GPTQ (2022) y AWQ (2023) usan unos cientos de textos de ejemplo para ver qué pesos importan más y protegerlos.
- **Mezclar precisiones**: las capas más sensibles, como la tabla de embeddings o la última capa, se dejan con más bits. Por eso un archivo «de 4 bits» suele pesar entre 4,5 y 5 bits por peso.

¿Cuánto se pierde? Como regla general, que hay que confirmar con cada modelo y cada tarea: en **8 bits**, casi nada medible; en **4 bits** con un buen método, poco en la mayoría de las tareas, con más pérdida en matemática, código y en idiomas con menos datos; en **3 y 2 bits**, la calidad cae rápido. Los modelos pequeños sufren más que los grandes, porque cada peso carga más información. Y la forma honesta de saberlo es la del capítulo anterior: evaluar la versión cuantizada en tu caso, no la original.

La cuantización tiene una ventaja que no es obvia: **acelera**. Al generar, por cada token el modelo tiene que leer todos sus pesos desde la memoria, y en ese paso la GPU pasa más tiempo esperando datos que calculando. Si los pesos ocupan la cuarta parte, se leen en la cuarta parte del tiempo.

> **Laboratorio interactivo: El mismo modelo en 16, 8 y 4 bits**
>
> La capa de salida de Colibrí, que comparte sus 128 pesos con la tabla de embeddings del capítulo 2 (32 tokens × 4 números) y decide qué token sigue a «El cielo es». Elige los bits y el tamaño del bloque, enciende un valor atípico y mira cómo cada peso cae a su escalón, cómo cambia la distribución del siguiente token y qué responde el modelo en 16, 8 y 4 bits, con la memoria y la velocidad que tendría un modelo de 8B en una portátil.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-lab-2

### Práctica (en el navegador): Cuánto pesa cada cuantización de un mismo modelo

Los repositorios de modelos en formato GGUF publican el mismo modelo en muchas cuantizaciones. Vas a calcular cuántos bits por peso usa cada una. Solo necesitas el navegador y una calculadora.

1. Abre la [lista de archivos de Llama 3.2 3B en GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/tree/main), un repositorio público de la comunidad.
2. Anota el tamaño de los archivos `f16`, `Q8_0`, `Q6_K`, `Q4_K_M` y `Q3_K_L`.
3. El modelo tiene unos 3.210 millones de parámetros. Para cada archivo calcula: tamaño en GB × 8 ÷ 3,21 = bits por peso.
4. En la ficha del repositorio, busca la tabla donde el autor describe la calidad que espera de cada archivo.

**Qué observar:** el `f16` da 16 bits por peso y el `Q8_0` unos 8,5 (los 8 bits más la escala de cada bloque). El `Q4_K_M` da cerca de 5, no 4: las escalas por bloque y las capas que se dejan con más bits suman. Pasar de 16 a unos 5 bits divide el archivo por tres, y eso es lo que permite correr modelos en una portátil común.

## Mezcla de expertos: muchos parámetros, pocos activos

Hasta aquí, cada token pasaba por **todos** los pesos del modelo. La **mezcla de expertos** (*mixture of experts*, MoE) rompe esa regla: reemplaza la red densa de cada bloque del Transformer (capítulo 3) por varias redes densas paralelas, los **expertos** (*experts*), y agrega un **enrutador** (*router*), una capa pequeña que, para cada token, elige cuáles pocos expertos lo procesan.

> **Imagínalo así.** Un hospital grande tiene decenas de especialistas, pero a ti te atienden dos: el que te asigna el triaje según tus síntomas. El hospital necesita espacio para todos los especialistas, aunque cada paciente use el tiempo de unos pocos. Así, puede saber mucho más que un consultorio de médico general sin que cada consulta tarde más.

*Diagrama: **Un token en una capa de mezcla de expertos.** El token llega desde la atención; ① el enrutador calcula un puntaje para cada uno de los 8 expertos; ② elige los 2 con puntaje más alto; ③ el token pasa solo por esos dos (los demás quedan apagados); ④ sus salidas se suman ponderadas por los puntajes del enrutador y siguen a la capa siguiente. Abajo, la cuenta: todos los expertos ocupan memoria, pero cada token solo paga el cálculo de dos.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-diagrama-3))

La idea se publicó en 2017 y se volvió práctica en los modelos de lenguaje con Switch Transformer (2021). Dos ejemplos públicos dan las proporciones: Mixtral 8x7B (diciembre de 2023) tiene unos 47.000 millones de parámetros en total y usa unos 13.000 millones por token; DeepSeek-V3 (diciembre de 2024) tiene 671.000 millones en total y 37.000 millones activos. Hoy la usan muchos modelos grandes.

La consecuencia para elegir es doble. La **memoria** la fijan los parámetros **totales**: los 47.000 millones de Mixtral tienen que estar cargados, porque cualquier token puede ir a cualquier experto. El **cálculo y la velocidad** los fijan los parámetros **activos**: cada token cuesta como un modelo de 13.000 millones. Es un modelo caro de alojar y barato de usar, ideal para un servidor con mucha memoria y mucha gente. Para una portátil, donde la memoria es lo escaso, un modelo denso del mismo costo por token suele convenir más. El precio: hay que entrenar al enrutador para que reparta la carga entre los expertos.

## Destilación: un modelo pequeño que imita a uno grande

La tercera forma de achicar es entrenar un modelo pequeño para que imite a uno grande. La **destilación** (*knowledge distillation*) usa un modelo **maestro** (*teacher*) y un **estudiante** (*student*). La versión clásica ([Hinton y otros, 2015](https://arxiv.org/abs/1503.02531)) entrena al estudiante no solo con la respuesta correcta, sino con **toda la distribución de probabilidades** que produce el maestro. Si la frase es «el gato se subió al…», el maestro no dice solo «techo»: dice «techo» 40 %, «árbol» 30 %, «sofá» 15 %. Esas probabilidades, que Hinton llamó *conocimiento oscuro* (*dark knowledge*), enseñan qué alternativas son casi correctas, y el estudiante aprende más rápido y con menos datos. Para que las alternativas se vean, se suavizan con una temperatura alta, la misma idea del capítulo 6.

> **Imagínalo así.** Un aprendiz de cocina que solo prueba el plato terminado aprende despacio. Uno que mira al chef y lo escucha decir «podría ser comino, pero hoy va pimentón, y nunca canela» aprende también lo que casi funciona y lo que no funciona jamás.

DistilBERT (2019) es el ejemplo de manual: un 40 % más chico y un 60 % más rápido que BERT, conservando, según sus autores, el 97 % de su desempeño en comprensión del lenguaje. En los modelos generativos actuales se usa sobre todo una versión más simple: el maestro genera cientos de miles de respuestas (incluidos razonamientos completos, en los modelos del capítulo 8) y el estudiante se ajusta con ellas. Así, en enero de 2025, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) se publicó junto con seis versiones destiladas de entre 1.500 y 70.000 millones de parámetros, construidas sobre modelos abiertos de otras familias.

El estudiante hereda el estilo y buena parte de la habilidad del maestro, pero no todo su conocimiento: 3.000 millones de parámetros no guardan lo que guardan 300.000 millones. Funciona mejor cuanto más acotada es la tarea. Cuándo le conviene a un producto destilar o cuantizar, y qué dicen los términos de uso de los proveedores sobre entrenar con sus salidas, está en [¿Ajustar un modelo?](https://aaramirez.github.io/aplicaciones-con-ia/14-ajustar-un-modelo.html), del curso Aplicaciones con IA.

## Costo por token, latencia y dónde correrlo

Con un modelo que cabe, quedan dos preguntas: cuánto tarda y cuánto cuesta. Las dos se entienden mirando las dos fases de una respuesta.

Como viste en el capítulo 6, el **prellenado** (*prefill*) procesa todos los tokens de la entrada a la vez y fija el **tiempo hasta el primer token** (*time to first token*, TTFT); ahí manda el cálculo. La **decodificación** (*decode*) genera la respuesta token por token, y para cada token lee todos los pesos activos y la caché: ahí manda el **ancho de banda de memoria** (*memory bandwidth*), los gigabytes por segundo que la memoria puede entregar. La cota práctica es:

**tokens por segundo (una conversación) ≈ ancho de banda ÷ bytes leídos por token**

Un modelo de 8B en 16 bits pesa 16 GB: en una GPU con 1.000 GB/s da, como máximo, unos 60 tokens por segundo, la cuenta del capítulo 6. Cuantizado a unos 4,5 bits, unos 200. En una portátil con 100 GB/s, el de 4 bits da unos 20 tokens por segundo, una velocidad de lectura cómoda. Por eso las computadoras con **memoria unificada** (*unified memory*), compartida entre el procesador y la GPU y con mucho ancho de banda, se volvieron populares para correr modelos locales. El porqué del ancho de banda como límite, con el modelo *roofline*, está en [Computación paralela y GPU](https://aaramirez.github.io/computacion-paralela/temario.html).

Un servidor no atiende a una persona: junta las peticiones de muchas en **lotes** (*batching*) y lee los pesos una sola vez para todas. Con números de ejemplo: si una conversación sola recibe 60 tokens por segundo, 32 conversaciones juntas pueden recibir cerca de 50 cada una, y el equipo produce más de 1.500 tokens por segundo en total. Servidores de inferencia como [vLLM](https://docs.vllm.ai/) o llama.cpp se dedican a eso: lotes continuos, una administración cuidadosa de la caché KV y cuantización.

El costo sigue de ahí:

- **Por API**, se paga por millón de tokens, con un precio para los de entrada y otro, varias veces mayor, para los de salida (generar es más caro que leer). Muchos proveedores descuentan la entrada que se repite (caché del prompt) y los trabajos por lotes sin prisa. A fines de 2026 los precios van de centavos de dólar por millón de tokens en los modelos pequeños a decenas de dólares en los más grandes; cambian varias veces al año, así que consúltalos en la página del proveedor el día que decidas.
- **En equipo propio**, se paga por hora de GPU, se use o no. Con números de ejemplo: una GPU que cuesta 2 US$ por hora y produce 1.500 tokens por segundo en lotes genera 5,4 millones de tokens por hora, unos 0,37 US$ por millón. Pero eso es con el equipo ocupado todo el tiempo; si está ocupado el 20 % de las horas, el costo real por millón se multiplica por cinco. El **uso** (*utilization*) decide si el equipo propio conviene.

Dónde correrlo, entonces, depende del caso:

- **API en la nube**: para empezar, para volúmenes bajos o variables y cuando se necesita lo mejor de la frontera.
- **Servidor propio o nube con modelos abiertos**: volumen alto y constante, datos que no pueden salir, necesidad de ajustar el modelo. Cómo se opera, con su calculadora de API frente a servidor propio, está en [MLOps](https://aaramirez.github.io/mlops/temario.html).
- **Portátil**: desarrollo, prototipos, uso personal y privado, con modelos de 3.000 a unos 30.000 millones de parámetros cuantizados.
- **Teléfono o dispositivo**: modelos de 1.000 a 4.000 millones de parámetros, en 4 bits, para tareas acotadas sin conexión (resumir una notificación, corregir un texto).

> **Un caso real.** **Bajar de modelo sin perder calidad.** Un equipo que extraía datos de formularios escaneados empezó, como casi todos, con el modelo cerrado más grande de su proveedor: funcionaba muy bien y costaba demasiado al volumen de producción. Con un conjunto de 300 formularios ya revisados por personas, probó hacia abajo: el modelo mediano del mismo proveedor perdió un punto; un modelo abierto de unos 30.000 millones de parámetros cuantizado a 4 bits, en un servidor con una sola GPU, perdió dos, que recuperó con un ajuste fino pequeño sobre sus propios formularios. Se quedó con el abierto para el volumen diario y dejó el grande como respaldo para los formularios que el pequeño marcaba con baja confianza.

## Cerrar el círculo

Este capítulo cierra el curso. Empezaste con «¿De qué color es el cielo?» y la seguiste hacia adentro: 8 tokens (capítulo 1), un vector por token (capítulo 2) y la atención, capa tras capa (capítulo 3). Viste de dónde salen los pesos: el preentrenamiento (capítulo 4) y el ajuste que convierte al autocompletador en asistente (capítulo 5). Viste cómo sale «El cielo es azul.»: muestreando (capítulo 6), quitando ruido si la respuesta es una imagen (capítulo 7) y pensando antes de responder (capítulo 8). Al final, cómo se mide (capítulo 9) y cuánto cuesta cada pieza (capítulo 10).

Colibrí hizo todo ese recorrido con unos 530 parámetros. Un modelo de 70.000 millones hace las mismas operaciones; lo que cambia es la escala, y este capítulo la convirtió en gigabytes, tokens por segundo y dólares.

*Diagrama: **El mapa del curso, con la cuenta de cada pieza.** Es el mismo mapa del capítulo 1, ahora con todas las estaciones recorridas. La fila de arriba sigue la pregunta: tokens, embeddings, atención y generación, cada una con lo que cuesta en la factura (los tokens se cobran, la tabla de embeddings ocupa memoria, la caché KV crece con el contexto, los tokens de salida son los más caros). La fila de abajo muestra lo que fija los pesos y lo que extiende al modelo. La caja de evaluar y elegir, la última que faltaba, ahora está resaltada en rojo, y su flecha vuelve a la pregunta: el círculo se cierra cuando eliges el modelo más pequeño que la responde bien.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/10-abiertos-cerrados-y-costo.html#10-diagrama-4))

Cada pieza tiene su precio: los tokens del capítulo 1 son la unidad de cobro; la caché de claves y valores del capítulo 6 es la memoria que se come el contexto largo; la temperatura del capítulo 6 decide si tu evaluación se repite; el razonamiento del capítulo 8 multiplica los tokens de salida; y los parámetros que aprendió el capítulo 4 son los gigabytes que tienes que alojar. Elegir un modelo es juntar todas esas piezas en una decisión.

> **En la práctica.** **Un orden para elegir modelo.** 1) Define la tarea y arma tu conjunto de evaluación (capítulo 9 y Aplicaciones con IA). 2) Elige de tres a cinco candidatos con las tablas públicas, leídas con su margen. 3) Descarta por licencia y por dónde pueden ir los datos. 4) Prueba primero el más pequeño; sube de tamaño solo si la evaluación lo pide. 5) Para el que gana, haz la cuenta de memoria, latencia y costo a tu volumen real, y repítela cuando cambie el volumen o salga un modelo nuevo.

## La idea clave

Un modelo se elige por cinco números que se calculan, no por su posición en una tabla: la licencia que permite tu uso, la memoria (parámetros × bits, más la caché KV que crece con el contexto), la calidad medida en tu caso, la velocidad (que la fija el ancho de banda) y el costo por millón de tokens a tu nivel de uso. Cuantizar, mezclar expertos y destilar son tres formas de achicar el modelo o su costo. La regla que resume el curso: usar el modelo más pequeño que resuelva el caso, y subir solo cuando haga falta.

## Pruébate

### Pruébate

- **¿Cuánto ocupan los pesos de un modelo de 14.000 millones de parámetros en 16 bits y en 4 bits?**
  Respuesta: En 16 bits, 14 × 2 = 28 GB; en 4 bits, unos 7 GB (en la práctica algo más, unos 8 GB, por las escalas de cada bloque y las capas que se dejan con más bits).
- **¿Por qué la caché KV puede ocupar más memoria que los pesos?**
  Respuesta: Porque crece con cada token del contexto y hay una por conversación: con contextos largos y varias conversaciones a la vez, puede superar a los pesos, que son fijos.
- **¿Qué problema causan los valores atípicos al cuantizar y cómo se contiene?**
  Respuesta: Estiran la escala, de modo que casi todos los demás pesos caen en pocos escalones y pierden precisión. Se contiene con escalas por bloques pequeños, para que el atípico solo afecte su bloque, y con métodos que protegen los pesos importantes.
- **Un modelo de mezcla de expertos tiene 100.000 millones de parámetros totales y 10.000 millones activos. ¿Qué fija cada número?**
  Respuesta: Los totales fijan la memoria (todos los expertos deben estar cargados); los activos fijan el cálculo y la velocidad por token.
- **¿Por qué cuantizar un modelo lo hace generar más rápido?**
  Respuesta: Porque al generar cada token hay que leer todos los pesos desde la memoria, y la velocidad la limita el ancho de banda: si los pesos ocupan menos bytes, se leen en menos tiempo.
- **Una GPU propia cuesta lo mismo por hora y produce lo mismo por hora. ¿Por qué su costo por millón de tokens puede ser cinco veces el calculado?**
  Respuesta: Porque se paga por hora aunque esté ociosa: si solo está ocupada el 20 % del tiempo, cada token producido carga con las horas sin uso.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué diferencia hay entre los formatos de número FP16, BF16, FP8 y FP4, y por qué las GPU recientes agregan soporte para los de 8 y 4 bits?
   Pista: busca «FP8 E4M3 E5M2» y «microscaling formats MX».
2. ¿Qué es la atención paginada (*PagedAttention*) y qué problema de la caché KV resuelve?
   Pista: busca el artículo de vLLM.
3. ¿Qué es la atención latente de varias cabezas (*multi-head latent attention*) y cómo reduce la caché KV?
   Pista: busca «DeepSeek-V2 MLA».
4. ¿Qué es la perplejidad (*perplexity*) y por qué se usa para comparar versiones cuantizadas de un modelo?
   Pista: busca «llama.cpp perplexity quantization».
5. ¿Cómo se entrena un modelo directamente en pocos bits, en lugar de cuantizarlo después?
   Pista: busca «quantization-aware training» y «BitNet b1.58».

## Para saber más

### Para saber más

- [Mixtral of Experts](https://arxiv.org/abs/2401.04088) · el artículo de una mezcla de expertos abierta, en inglés
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) · los valores atípicos y la cuantización, en inglés
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · el artículo de la destilación, en inglés
- [La calculadora de memoria de modelos de Hugging Face](https://huggingface.co/spaces/hf-accelerate/model-memory-usage) · herramienta en línea, en inglés
