---
titulo: "Preentrenamiento: predecir la siguiente palabra"
curso: "Modelos de IA"
posicion: "Capítulo 04 de 10"
url: https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
---

# Preentrenamiento: predecir la siguiente palabra

*El Transformer del capítulo 3 empieza con miles de millones de números al azar: no sabe que el cielo es azul ni qué es una palabra. El preentrenamiento los ajusta con una sola tarea, repetida billones de veces: adivinar el token que sigue. Este capítulo explica esa tarea, los datos, las máquinas y las leyes de escala que guiaron la carrera de los modelos.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html.

Al terminar el capítulo 3 teníamos una máquina completa: tabla de embeddings, 28 bloques de atención y red densa, y una capa de salida. Llama 3.2 3B tiene unos 3.200 millones de números en esas piezas, los **parámetros** o **pesos** (*parameters*, *weights*). Recién construido, cada uno vale un número al azar. Si le preguntas «¿De qué color es el cielo?», responde una sopa de tokens sin sentido. A Colibrí, el modelo de juguete del curso, le pasa lo mismo: en el capítulo 2 elegimos a mano qué mide cada columna de su tabla para poder leerla, pero en un modelo de verdad nadie elige nada. Todos los números, los de la tabla de embeddings y los de cada capa, salen de este capítulo.

El **preentrenamiento** (*pretraining*) es la etapa que convierte esos números al azar en un modelo que sabe idiomas, datos del mundo, estilos de escritura y algo de razonamiento. Es, de lejos, la etapa más cara de la vida de un modelo, y su receta es sorprendentemente simple.

## El objetivo: predecir el siguiente token

La tarea completa del preentrenamiento es esta: dado un pedazo de texto, adivinar el token que viene después. Nada más.

> **Imagínalo así.** Imagina a alguien que, para aprender un idioma, lee millones de libros tapando cada palabra antes de leerla e intentando adivinarla. Al principio adivina al azar. Con el tiempo aprende que después de «el» suele venir un sustantivo. Más adelante, para adivinar el final de una novela policial, necesita haber entendido quién era el asesino. Nadie le explicó la gramática ni la trama: aprendió las dos porque le servían para adivinar mejor.

Lo valioso de este objetivo es que el texto trae su propia respuesta. En «El cielo es azul.», la respuesta correcta después de «El cielo es» es «␣azul», y está ahí mismo, en el texto. No hace falta que una persona etiquete nada. Por eso se le llama **aprendizaje autosupervisado** (*self-supervised learning*): las etiquetas salen de los datos.

Para medir qué tan bien adivina, se mira la probabilidad que el modelo le dio al token correcto. Si le dio 0,72 a «␣azul», bien; si le dio 0,01, mal. La medida estándar es la **entropía cruzada** (*cross-entropy*): el promedio de $-\ln p$ sobre todas las posiciones, donde $p$ es la probabilidad que el modelo le dio al token que de verdad venía.

$$
\mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\ln p_\theta\!\left(x_{t+1}\mid x_1,\dots,x_t\right)
$$

Se lee así: para cada posición $t$ del texto, el modelo con pesos $\theta$ da una probabilidad al token siguiente $x_{t+1}$ sabiendo todo lo anterior; se toma menos su logaritmo y se promedia. Si el modelo acierta con seguridad, $p$ se acerca a 1 y $-\ln p$ a 0. Si le da probabilidad casi nula al correcto, la pérdida se dispara. Esa cantidad se mide en **nats** (*nats*), la unidad que sale de usar el logaritmo natural.

Otra forma de leer la pérdida es la **perplejidad** (*perplexity*), que es $e^{\mathcal{L}}$: cuántas opciones igual de probables tendría que barajar el modelo, en promedio, en cada paso. Un modelo al azar con 128.256 tokens tiene perplejidad 128.256; un modelo que en cada paso duda entre dos opciones tiene perplejidad 2.

*Diagrama: **El objetivo del preentrenamiento.** La fila de entrada es «El cielo es azul»; la fila de objetivos es la misma frase corrida un lugar. En cada posición, el Transformer (azul) da una probabilidad al token correcto (rosa): 0,20 a «cielo» después de «El», 0,45 a «es», 0,72 a «azul» y 0,60 al punto. La pérdida de cada posición es $-\ln p$, y el promedio, 0,81 nats, equivale a una perplejidad de 2,25. La flecha violeta es el entrenamiento: mueve los pesos para que esas probabilidades suban.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-diagrama-1))

Gracias a la máscara causal del capítulo 3, un mismo texto de 8.000 tokens da 8.000 ejercicios de adivinanza a la vez, cada posición mirando solo hacia atrás. El modelo no tiene que leer el texto 8.000 veces: hace una sola pasada y calcula todas las pérdidas en paralelo.

Después de cada pasada viene la corrección. Con la **retropropagación** (*backpropagation*) se calcula, para cada uno de los miles de millones de pesos, hacia dónde moverlo para que la pérdida baje, y un optimizador como **Adam** lo mueve un poquito en esa dirección. Esa es la mecánica general del **descenso de gradiente** (*gradient descent*), y está explicada en [Aprendizaje profundo](https://aaramirez.github.io/aprendizaje-profundo/temario.html). Aquí importa la escala: un modelo actual repite ese ciclo cientos de miles de veces, cada vez con millones de tokens.

> **Laboratorio interactivo: Un modelo de caracteres que se entrena en la página**
>
> Este modelo predice la letra siguiente mirando las anteriores, y se entrena aquí mismo con un párrafo, con la misma pérdida de entropía cruzada. Pulsa «Entrenar 10 pasos», luego «Entrenar 100» y «Hasta 1000», y compara el texto que genera en cada momento. Cambia cuántas letras de contexto mira y vuelve a entrenar.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-lab-2

Fíjate en dos cosas. Primero, el modelo pasa por etapas: letras al azar, letras frecuentes con espacios, sílabas, palabras cortas. Nadie le explicó qué es una palabra; la descubrió porque le servía para adivinar. Segundo, con tan poco texto, al final repite trozos literales del párrafo: lo memorizó. Un modelo grande ve tantos datos distintos que, en vez de memorizar cada frase, se ve obligado a aprender patrones generales. Esa es la apuesta del preentrenamiento: **a escala suficiente, predecir el siguiente token obliga a aprender mucho sobre el mundo**. Para completar «La capital de Francia es», hace falta saber geografía; para completar la última línea de una demostración, hace falta seguir la matemática.

## Los datos: web, libros, código; limpieza y deduplicación

Si el objetivo es simple, los datos son donde está el trabajo. Un modelo actual se preentrena con billones de tokens: GPT-3, en 2020, usó unos 300.000 millones; la ficha pública de Llama 3 (2024) habla de más de 15 billones. (En español, un billón es un millón de millones: $10^{12}$.)

> **Imagínalo así.** El petróleo crudo no se echa directamente al tanque del auto: pasa por una refinería que separa lo útil, descarta las impurezas y mezcla los productos en proporciones precisas. Con los datos pasa lo mismo: de lo que se descarga de internet, la mayor parte se tira, y lo que queda se mezcla con otras fuentes según una receta.

La fuente principal es la web. **Common Crawl** (*Common Crawl*), una organización sin fines de lucro, rastrea y publica cada mes miles de millones de páginas. Sobre esa materia prima, los equipos aplican una cadena de pasos:

1. **Extraer el texto.** Una página trae menús, publicidad, código HTML y botones. Se conserva solo el texto principal.
2. **Filtrar por idioma.** Un clasificador decide en qué idioma está cada página. El inglés domina: los demás idiomas tienen mucho menos texto disponible, y esa es una de las razones por las que los modelos suelen ser mejores en inglés.
3. **Filtrar por calidad.** Reglas simples (demasiado corto, demasiados símbolos, líneas repetidas) y clasificadores entrenados para reconocer texto bien escrito o educativo. Este paso descarta la mayor parte de lo que queda.
4. **Eliminar duplicados** (*deduplication*). La web está llena de copias: la misma noticia en cien sitios, los mismos términos y condiciones en miles. Los duplicados hacen que el modelo memorice en lugar de generalizar y desperdician cómputo. Se eliminan las copias exactas y también las casi iguales, con técnicas como MinHash.
5. **Quitar lo que no debe entrar.** Datos personales, contenido tóxico y, cada vez más, las preguntas de los exámenes con que después se evaluará el modelo. Si el examen estaba en los datos, la nota no vale (el capítulo 9 trata esa **contaminación**).
6. **Mezclar y tokenizar.** La web filtrada se combina con código, libros, artículos científicos, matemáticas y enciclopedias. La proporción de cada fuente es una decisión clave: se ha visto que más código y más matemáticas mejoran el razonamiento, incluso en tareas que no son de programar.

*Diagrama: **El camino de los datos.** Cada caja es un paso, de arriba hacia abajo, y la barra de la derecha muestra, de forma ilustrativa, cuánto texto sobrevive: cada filtro deja menos, y el de calidad es el que más descarta. Abajo, en naranja, la mezcla final con otras fuentes y la tokenización del capítulo 1.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-diagrama-2))

### Práctica (en el navegador): Mira por dentro un conjunto de datos de preentrenamiento

FineWeb es un conjunto de datos abierto, publicado por Hugging Face en 2024, con unos 15 billones de tokens de páginas web en inglés ya filtradas. FineWeb 2 hace lo mismo para más de mil idiomas. Vas a mirar sus filas en el visor público, sin cuenta.

1. Abre [huggingface.co/datasets/HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) y baja hasta el visor de datos (*Dataset Viewer*).
2. Lee cinco o seis filas de la columna `text`. Mira también las columnas `url`, `language_score` y `token_count`.
3. Abre [huggingface.co/datasets/HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), busca en el visor un subconjunto en español (su nombre empieza con `spa_`) y compara.
4. Abre [huggingface.co/datasets/HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) y mira la columna `score`: es la nota de un clasificador que estima cuán educativa es cada página.

**Qué observar:** el texto ya viene limpio, sin menús ni HTML, y cada fila es un documento completo. Hay de todo: recetas, foros, noticias, manuales. El visor puede tardar en cargar o mostrar los subconjuntos con otros nombres; si pasa, busca en la ficha la lista de idiomas. Lo que ves es el tipo de texto del que un modelo base aprende todo lo que sabe, y también sus errores y sesgos.

## El entrenamiento a gran escala: GPU, paralelismo y semanas de cómputo

¿Cuánto trabajo es preentrenar un modelo? Hay una regla práctica muy usada: el cómputo total es aproximadamente $C \approx 6\,N\,D$ operaciones, donde $N$ es la cantidad de parámetros y $D$ la de tokens de entrenamiento. Para un modelo de 8.000 millones de parámetros con 15 billones de tokens:

$$
C \approx 6 \times 8\times10^{9} \times 15\times10^{12} = 7{,}2\times10^{23}\ \text{operaciones}
$$

> **Imagínalo así.** Construir una represa no es un trabajo para una cuadrilla, sino para miles de obreros coordinados durante meses: unos excavan, otros cargan, otros vierten concreto, y si uno se detiene, el resto lo nota. Un preentrenamiento grande es una obra así, con GPU en lugar de obreros.

Una GPU de centro de datos actual hace del orden de $10^{14}$ a $10^{15}$ operaciones por segundo en la práctica. Aun en el mejor caso, $7{,}2\times10^{23}$ operaciones son años de trabajo para una sola GPU. La ficha pública de Llama 3 8B reporta 1,3 millones de horas de GPU, y la de Llama 3 70B, 6,4 millones. Por eso se entrena en miles de GPU a la vez durante semanas o meses.

Repartir el trabajo no es trivial, porque el modelo no cabe en una sola GPU. Entrenar con Adam exige guardar, por cada parámetro, el peso, su gradiente y dos promedios del optimizador: en la práctica, unos 16 bytes por parámetro. Para 8.000 millones de parámetros son unos 128 GB, más que los 80 GB de una GPU grande. Hay tres formas de repartir, y los entrenamientos grandes combinan las tres:

- **Paralelismo de datos** (*data parallelism*): cada GPU tiene una copia del modelo y procesa un lote distinto de textos; al final de cada paso se promedian los gradientes. Variantes como FSDP o ZeRO, además, reparten entre las GPU los pesos y los estados del optimizador para que quepan.
- **Paralelismo de tensores** (*tensor parallelism*): una misma matriz se corta en pedazos y cada GPU multiplica el suyo. Exige conexiones muy rápidas entre GPU, así que se usa dentro de un mismo servidor.
- **Paralelismo de tubería** (*pipeline parallelism*): las capas se reparten en orden, como estaciones de una línea de montaje.

*Diagrama: **Tres formas de repartir el entrenamiento.** A la izquierda, paralelismo de datos: cuatro GPU con el modelo completo, cada una con su lote (naranja), y los gradientes que se promedian (violeta). Al centro, paralelismo de tensores: una matriz cortada en cuatro columnas, una por GPU. A la derecha, paralelismo de tubería: las 28 capas repartidas en cuatro GPU y los lotes que suben de una a otra.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-diagrama-3))

A esa escala aparecen problemas que en un experimento pequeño no existen. Las GPU fallan: con miles trabajando semanas, alguna se rompe cada pocas horas, y el entrenamiento guarda copias de seguridad de los pesos para retomar desde ahí. La pérdida a veces da saltos bruscos hacia arriba y hay que volver atrás. Para ahorrar memoria y tiempo, las cuentas se hacen con números de 16 bits en lugar de 32. Una parte importante del oficio de preentrenar es, sencillamente, ingeniería de sistemas.

## Las leyes de escala: parámetros, datos y cómputo (Kaplan, Chinchilla)

Con presupuestos de decenas o cientos de millones de dólares, nadie quiere adivinar. La gran sorpresa de 2020 fue que la pérdida de un modelo se puede **predecir** antes de entrenarlo.

> **Imagínalo así.** Cuando estudias para un examen, las primeras horas suben mucho la nota y cada hora extra la sube un poco menos. Lo notable es que esa curva, en los modelos de lenguaje, es tan regular que con unos pocos experimentos pequeños se puede calcular la nota que sacaría un estudiante cien veces más grande que estudie cien veces más.

En 2020, un equipo de OpenAI (Kaplan y otros) entrenó cientos de modelos de distintos tamaños y encontró **leyes de escala** (*scaling laws*): la pérdida baja como una potencia de los parámetros, de los datos y del cómputo. En un gráfico con los dos ejes en escala logarítmica, esas curvas son rectas casi perfectas a lo largo de muchos órdenes de magnitud. Su conclusión práctica fue que, con más cómputo, convenía sobre todo agrandar el modelo.

En 2022, un equipo de DeepMind (Hoffmann y otros) revisó la pregunta con más cuidado: con un presupuesto fijo de cómputo, ¿cuántos parámetros y cuántos tokens? Ajustaron una fórmula de este tipo:

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

Se lee así: hay un piso $E$ que ningún modelo puede bajar (la incertidumbre propia del texto), más un término que se achica al crecer los parámetros $N$ y otro que se achica al crecer los datos $D$. Su respuesta fue que parámetros y datos deben crecer **juntos**, a razón de unos **20 tokens por parámetro**. Los modelos de la época, como GPT-3 con 175.000 millones de parámetros y 300.000 millones de tokens, estaban demasiado grandes para los datos que habían visto.

> **Un caso real.** **Chinchilla contra Gopher.** Para probarlo, DeepMind entrenó Chinchilla, un modelo de 70.000 millones de parámetros con 1,4 billones de tokens, usando el mismo cómputo que había gastado en Gopher, de 280.000 millones de parámetros y 300.000 millones de tokens. Chinchilla, cuatro veces más pequeño, superó a Gopher en casi todas las pruebas. Además, al ser más pequeño, era más barato de usar. Desde entonces, a esa proporción de unos 20 tokens por parámetro se la llama «óptima según Chinchilla».

> **Laboratorio interactivo: La curva de pérdida con escala**
>
> La fórmula del laboratorio es la ley de escala ajustada a los datos de Chinchilla (en la versión revisada por Besiroglu y otros, 2024). Mueve los parámetros y los tokens y mira la pérdida predicha, el cómputo y cuántos días de GPU costaría. Prueba los botones de los modelos publicados. En la vista «Mismo cómputo, otro reparto», busca el punto verde: el mejor reparto para ese presupuesto.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-lab-1

La historia no terminó en Chinchilla. Esa proporción minimiza el costo de **entrenar**, pero un modelo se entrena una vez y se usa millones de veces. Un modelo más pequeño entrenado con muchos más tokens llega a una pérdida algo peor que la óptima para su cómputo, pero es mucho más barato y rápido de usar. Por eso muchos modelos abiertos recientes se entrenan muy por encima de los 20 tokens por parámetro: Llama 3 8B vio unos 15 billones de tokens, casi 1.900 por parámetro. Las leyes de escala siguen siendo la brújula; lo que cambió es qué se quiere optimizar.

## Capacidades emergentes: realidad y debate

Si la pérdida baja suave y predecible, ¿las habilidades también aparecen suave y predecibles? En 2022, un estudio de Google (Wei y otros) llamó **capacidades emergentes** (*emergent abilities*) a las que parecían ausentes en modelos pequeños y aparecían de golpe al pasar cierto tamaño: sumar números de varias cifras, resolver ciertos acertijos, seguir instrucciones en varios pasos.

> **Imagínalo así.** Un examen de «todo o nada» puede engañar. Si un estudiante mejora un poco cada semana en cada paso de un problema de cinco pasos, su nota en «problema completo bien resuelto» se queda en cero durante semanas y luego sube de golpe. El aprendizaje fue gradual; el salto lo puso la forma de calificar.

En 2023, otro equipo (Schaeffer y otros) mostró que muchos de esos saltos dependen justamente de la métrica. Si un modelo acierta cada token de una respuesta de cinco tokens con probabilidad $p$, la probabilidad de acertar los cinco es $p^5$. Cuando $p$ sube suavemente de 0,5 a 0,7, a 0,9 y a 0,97, la respuesta completa pasa de 3 % a 17 %, a 59 % y a 86 %: una curva que parece un salto aunque lo de abajo cambió de a poco. Medidas con métricas continuas, muchas de esas capacidades crecen suave.

El debate sigue abierto, y las dos partes tienen algo de razón. La pérdida promedio es muy predecible; una habilidad concreta, en una tarea concreta, lo es mucho menos. Para quien usa modelos, la lección práctica es desconfiar de dos frases: «este modelo no puede hacer X» (puede que el siguiente sí) y «este modelo de pronto razona» (puede ser una forma de medir).

## El modelo base: autocompleta, no conversa

Al terminar el preentrenamiento queda un **modelo base** (*base model*, también *pretrained model*). Sabe muchísimo, pero hace una sola cosa: continuar el texto que recibe de la forma más probable según lo que leyó.

Si le das «¿De qué color es el cielo?», puede responder «Azul», pero también puede seguir con otra pregunta, porque en la web una pregunta suelta suele estar en una lista de preguntas frecuentes. No sabe que tú esperas una respuesta, ni cuándo terminar, ni que debe ser amable o rechazar un pedido dañino. Tampoco conoce los tokens especiales con que las aplicaciones de chat separan los turnos de la conversación.

Con un modelo base se puede trabajar, pero hay que «disfrazar» el pedido de documento. En 2020, el artículo de GPT-3 mostró que si el texto de entrada tiene forma de examen resuelto, con algunos ejemplos de pregunta y respuesta, el modelo continúa respondiendo la pregunta nueva. A eso se le llamó **aprendizaje con pocos ejemplos** (*few-shot learning*): el modelo no cambia sus pesos, solo imita el patrón del texto.

> **Laboratorio interactivo: El modelo base frente al modelo de chat**
>
> Elige un pedido y la forma de entregarlo: texto suelto, como documento de preguntas y respuestas o con la plantilla de chat. Arriba ves el texto exacto que entra al modelo; abajo, lo que suele hacer cada tipo de modelo. Busca la combinación en la que el modelo base sí responde.
>
> Salidas ilustrativas, escritas para el curso según el comportamiento típico de cada tipo de modelo. La plantilla es la de la familia Llama 3. Puedes reproducir la comparación con la práctica de esta sección.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-lab-3

### Práctica (en la terminal): El mismo modelo, base y ajustado

Ollama publica Llama 3.2 1B en dos versiones: la base (etiqueta `text`) y la ajustada para conversar. Vas a hacerles la pregunta del curso a las dos. Necesitas Ollama (capítulo 3) y unos 2 GB de espacio; cualquier par base y ajustado de otro modelo pequeño sirve.

```
ollama pull llama3.2:1b-text-q4_K_M
ollama pull llama3.2:1b
ollama run llama3.2:1b-text-q4_K_M "¿De qué color es el cielo?"
ollama run llama3.2:1b "¿De qué color es el cielo?"
ollama run llama3.2:1b-text-q4_K_M "Pregunta: ¿Cuál es la capital de Chile? Respuesta: Santiago. Pregunta: ¿De qué color es el cielo? Respuesta:"
ollama show llama3.2:1b-text-q4_K_M --template
ollama show llama3.2:1b --template
```

1. Corre las dos primeras preguntas y compara: ¿cuál responde y cuál sigue escribiendo otra cosa? Si el modelo base no se detiene, córtalo con Ctrl+C.
2. Corre la tercera, con formato de documento, y mira si ahora el modelo base responde.
3. Compara las dos plantillas que muestra `--template`.

**Qué observar:** el modelo base suele continuar el texto como si fuera una página (más preguntas, otra lista, un párrafo cualquiera) y no sabe cuándo parar; con el formato de preguntas y respuestas suele contestar, y luego inventa la pregunta siguiente. El ajustado responde y se detiene. La plantilla del modelo base es solo el texto tal cual; la del ajustado envuelve tu mensaje en tokens especiales como `<|start_header_id|>`. Las salidas cambian en cada corrida: el muestreo es el tema del capítulo 6.

Convertir ese autocompletador en un asistente que responde, se detiene y rechaza lo que no debe es el trabajo del capítulo 5. Es mucho más barato que el preentrenamiento, pero cambia por completo cómo se comporta el modelo.

*Diagrama: **La vida de un modelo de lenguaje.** A la izquierda, el preentrenamiento (violeta, este capítulo), con billones de tokens y la mayor parte del cómputo. Produce el modelo base, que autocompleta. Las dos etapas punteadas, ajuste con instrucciones y preferencias, son el capítulo 5, y terminan en el modelo de chat (rosa). Abajo, una barra ilustrativa: casi todo el cómputo se va en la primera etapa.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/04-preentrenamiento.html#04-diagrama-4))

## Los derechos de autor de los datos de entrenamiento

Los billones de tokens del preentrenamiento incluyen libros, noticias, código y obras de millones de personas que no fueron consultadas. Si eso es un uso legítimo, quién debe recibir qué y cómo puede un autor excluir su obra son preguntas que hoy se discuten en tribunales y en leyes de varios países. Se tratan en [IA responsable](https://aaramirez.github.io/ia-responsable/temario.html); aquí basta con saber que la composición de los datos no es solo una decisión técnica.

## La idea clave

Predecir el siguiente token, a escala suficiente, obliga a aprender mucho sobre el mundo. El objetivo es simple y no necesita etiquetas; el trabajo está en los datos (filtrar, deduplicar, mezclar) y en la ingeniería para repartir billones de operaciones entre miles de GPU. Las leyes de escala hacen predecible la pérdida y dicen cómo repartir el cómputo entre parámetros y datos. El resultado es un modelo base que sabe mucho y solo autocompleta.

## Pruébate

### Pruébate

- **¿Por qué el preentrenamiento se llama autosupervisado?**
  Respuesta: Porque las respuestas correctas salen del propio texto: el token siguiente está en los datos y no hace falta que una persona etiquete nada.
- **Un modelo le da probabilidad 0,5 al token correcto en cada posición. ¿Cuál es su pérdida y su perplejidad?**
  Respuesta: La pérdida es $-\ln 0{,}5 \approx 0{,}69$ nats por token y la perplejidad es $e^{0{,}69}=2$: en promedio duda entre dos opciones igual de probables.
- **¿Por qué se eliminan los duplicados de los datos?**
  Respuesta: Porque hacen que el modelo memorice en lugar de generalizar, desperdician cómputo y, si incluyen preguntas de evaluación, inflan las notas.
- **Con la regla $C \approx 6ND$, ¿cuánto cómputo cuesta un modelo de 1.000 millones de parámetros con 20.000 millones de tokens?**
  Respuesta: $6 \times 10^{9} \times 2\times10^{10} = 1{,}2\times10^{20}$ operaciones.
- **¿Qué cambió Chinchilla respecto de la recomendación de 2020?**
  Respuesta: Mostró que, con cómputo fijo, parámetros y datos deben crecer juntos (unos 20 tokens por parámetro), y que los modelos de entonces estaban demasiado grandes para los datos que habían visto.
- **¿Por qué Llama 3 8B se entrenó con muchos más tokens que el óptimo de Chinchilla?**
  Respuesta: Porque ese óptimo minimiza el costo de entrenar, pero un modelo pequeño entrenado más tiempo es más barato y rápido de usar, y se usa millones de veces.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿De dónde sale el 6 de la regla $C \approx 6ND$? ¿Qué parte corresponde a la pasada hacia adelante y qué parte a la retropropagación?
   Pista: busca «transformer FLOPs per token 6N».
2. ¿Qué es el formato de números bfloat16 y por qué los entrenamientos lo prefieren al formato de 16 bits clásico?
   Pista: busca «bfloat16 vs float16 dynamic range».
3. ¿Cómo encuentra MinHash documentos casi iguales sin comparar cada par de documentos?
   Pista: busca «MinHash locality sensitive hashing near duplicates».
4. ZeRO tiene tres etapas. ¿Qué reparte cada una entre las GPU y cuánta memoria ahorra?
   Pista: busca «ZeRO optimizer stages 1 2 3».
5. ¿Qué es un «pico de pérdida» (*loss spike*) y qué técnicas usan los equipos para evitarlos o recuperarse?
   Pista: busca «loss spikes large language model training stability».

## Para saber más

### Para saber más

- [Training Compute-Optimal Large Language Models (Hoffmann y otros, 2022)](https://arxiv.org/abs/2203.15556) · el artículo de Chinchilla, en inglés
- [Scaling Laws for Neural Language Models (Kaplan y otros, 2020)](https://arxiv.org/abs/2001.08361) · artículo original, en inglés
- [Chinchilla Scaling: A replication attempt (Besiroglu y otros, 2024)](https://arxiv.org/abs/2404.10102) · la revisión de la fórmula que usa el laboratorio, en inglés
- [FineWeb: decanting the web for the finest text data at scale](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) · cómo se limpia un conjunto de datos de la web, en inglés
