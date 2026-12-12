# Modelos de IA

> Cómo funciona por dentro un modelo de lenguaje: tokens, embeddings, atención y el Transformer, cómo se entrena y se alinea, cómo genera y razona, y cómo se evalúa y se elige.

Autor: Alexander A. Ramírez M.. Licencia: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es). Sitio: https://aaramirez.github.io/modelos-de-ia/

---

# Tabla de contenido

*Los 10 capítulos con sus secciones y sus laboratorios.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/temario.html.

## Parte 1 · Del texto a los números

Un modelo no lee letras: lee pedazos de texto convertidos en vectores que guardan su significado.

### 01. Del texto a los números: tokenización

Cómo se parte el texto en tokens, por qué el español gasta más que el inglés y qué errores nacen ahí.

- Por qué no letras ni palabras completas
- BPE: unir los pares más frecuentes
- WordPiece, SentencePiece y los tokenizadores por bytes
- El vocabulario y los tokens especiales
- Idiomas, números y código: quién gasta más tokens
- Errores que nacen en el tokenizador: contar letras, invertir palabras, aritmética
- Tokens y costo: lo que se cobra y lo que cabe en el contexto

**Laboratorios**

- El tokenizador en vivo: escribe un texto y mira sus tokens, sus identificadores y cuántos son
- La misma frase en español, inglés y en código: compara la cantidad de tokens
- Entrena un BPE de juguete sobre un párrafo y mira cómo se forman los tokens

**La idea clave:** El modelo ve tokens, no letras: muchas de sus rarezas se explican mirando cómo se partió el texto.

### 02. Embeddings y espacios semánticos

Cada token y cada frase como un punto en un espacio donde lo parecido queda cerca.

- Un vector por token: la tabla de embeddings
- Word2vec (2013) y la hipótesis distribucional
- Aritmética de significados: rey − hombre + mujer
- Similitud coseno
- Embeddings de frases y documentos
- Embeddings contextuales: «banco» de peces y «banco» de dinero
- Sesgos que viven en el espacio
- Lo que está en otros cursos: bolsa de palabras y TF-IDF en Ciencia de datos; embeddings en un RAG, en Aplicaciones con IA

**Laboratorios**

- Un mapa de palabras y frases: escribe términos y mira dónde caen en 2D
- Aritmética de vectores: arma analogías y mira cuál es el vecino más cercano
- Buscador semántico: compara la búsqueda por palabras exactas con la búsqueda por significado

**La idea clave:** El significado como geometría: lo parecido está cerca y la búsqueda se vuelve medir distancias.

## Parte 2 · La arquitectura

La atención deja que cada token mire a todos los demás; apilada en capas, forma el Transformer.

### 03. Atención y el Transformer

Consultas, claves y valores, varias cabezas y capas apiladas: la arquitectura de todos los modelos actuales.

- El problema que dejaron las redes recurrentes (en Aprendizaje profundo)
- La atención: cada token pregunta, los demás responden
- Consultas, claves y valores
- Atención de varias cabezas
- La posición: codificaciones sinusoidales y rotatorias
- El bloque del Transformer: atención, red densa, residuos y normalización
- Codificador, decodificador y solo decodificador: BERT frente a GPT
- La ventana de contexto: su costo cuadrático y la economía del contexto

**Laboratorios**

- El mapa de atención de una frase: elige una capa y una cabeza y mira a qué token atiende cada palabra
- Calcula la atención a mano para tres tokens, con las matrices Q, K y V a la vista
- Recorre un Transformer de una capa a otra con la pregunta del curso

**La idea clave:** La atención: cada parte de la entrada decide a qué otras partes mirar.

## Parte 3 · Cómo se entrena

Primero el modelo aprende el idioma y el mundo prediciendo texto; después aprende a conversar y a ser útil.

### 04. Preentrenamiento: predecir la siguiente palabra

Un objetivo simple, billones de tokens y las leyes de escala que guiaron la carrera de los modelos.

- El objetivo: predecir el siguiente token
- Los datos: web, libros, código; limpieza y deduplicación
- El entrenamiento a gran escala: GPU, paralelismo y semanas de cómputo
- Las leyes de escala: parámetros, datos y cómputo (Kaplan, Chinchilla)
- Capacidades emergentes: realidad y debate
- El modelo base: autocompleta, no conversa
- Los derechos de autor de los datos de entrenamiento están en IA responsable

**Laboratorios**

- La curva de pérdida con escala: mueve parámetros y tokens y mira la pérdida predicha
- Un modelo de caracteres que se entrena en la página: el texto que genera a los 10, 100 y 1000 pasos
- El modelo base frente al modelo de chat: la misma pregunta, dos comportamientos

**La idea clave:** Predecir el siguiente token, a escala suficiente, obliga a aprender mucho sobre el mundo.

### 05. Ajuste fino, instrucciones, RLHF y DPO

Cómo un modelo base se convierte en un asistente que sigue instrucciones y rechaza lo que no debe hacer.

- Ajuste fino supervisado con instrucciones
- Ajuste eficiente: LoRA y QLoRA
- RLHF: preferencias humanas, modelo de recompensa y PPO (el algoritmo está en Aprendizaje por refuerzo)
- DPO: aprender de preferencias sin refuerzo explícito
- IA constitucional y retroalimentación con IA
- Lo que el alineamiento cambia y lo que no: complacencia y rechazos de más
- Cuándo le conviene a un producto ajustar un modelo está en Aplicaciones con IA

**Laboratorios**

- El mismo modelo antes y después de alinearlo: compara respuestas a las mismas preguntas
- Arma un pequeño conjunto de preferencias y mira cómo cambia la respuesta preferida
- LoRA: cuántos parámetros se entrenan según el rango, frente al ajuste completo

**La idea clave:** Preentrenar da el conocimiento; ajustar y alinear dan el comportamiento.

## Parte 4 · Cómo genera y razona

La respuesta sale de muestrear probabilidades; con imágenes, de quitar ruido; y a veces el modelo piensa antes de hablar.

### 06. Generar: temperatura, top-p y muestreo

Cómo se elige cada token de la respuesta y por qué la misma pregunta no da siempre la misma respuesta.

- De los *logits* a una distribución sobre el vocabulario
- Codicioso y búsqueda en haz
- Muestreo con temperatura
- Top-k y top-p
- Generar token por token: la caché de claves y valores y la latencia
- Decodificación restringida: forzar un formato
- Decodificación especulativa

**Laboratorios**

- Mueve la temperatura y top-p y mira la distribución del siguiente token y el texto que sale
- La misma pregunta generada 10 veces con cada configuración: cuánto varía

**La idea clave:** Generar es muestrear: la temperatura regula cuánto se arriesga el modelo.

### 07. Modelos multimodales e imágenes: los modelos de difusión

Modelos que ven, oyen y dibujan: imágenes como tokens y la imagen que aparece desde el ruido.

- Imágenes como tokens: el Transformer de visión
- CLIP: texto e imagen en el mismo espacio
- Modelos que leen imágenes y documentos
- Difusión: agregar ruido y aprender a quitarlo
- Guiar la difusión con texto
- Difusión latente
- Audio, voz y video

**Laboratorios**

- La imagen que aparece desde el ruido: recorre los pasos de un modelo de difusión
- CLIP en vivo: compara una imagen con varias descripciones y mira la similitud de cada una
- Mueve la escala de guía y mira cuánto obedece la imagen al texto

**La idea clave:** Generar quitando ruido paso a paso, guiado por un texto.

### 08. Razonamiento: cadenas de pensamiento y modelos que piensan antes de responder

Por qué escribir pasos intermedios mejora las respuestas y cómo se entrena a un modelo para pensar.

- La cadena de pensamiento: «pensemos paso a paso»
- Por qué funciona: más cómputo por respuesta
- Autoconsistencia: varias cadenas y votar
- Modelos de razonamiento entrenados con refuerzo y recompensas verificables
- Escalar en el momento de responder: el presupuesto de pensamiento
- Herramientas dentro del razonamiento: buscar, calcular, ejecutar código
- Lo que el razonamiento visible dice y no dice de lo que hace el modelo

**Laboratorios**

- Un problema resuelto con y sin cadena de pensamiento, con el porcentaje de aciertos sobre 50 intentos
- Mueve el presupuesto de pensamiento y mira la precisión, la latencia y el costo

**La idea clave:** Pensar en voz alta es cómputo extra que el modelo usa para acertar.

## Parte 5 · Evaluar y elegir

Saber qué tan bueno es un modelo y cuál conviene para cada caso, sin creerle a la tabla de posiciones.

### 09. Evaluar modelos: benchmarks, contaminación, personas y jueces

Qué mide cada benchmark, por qué se satura y cómo leer una tabla de resultados con espíritu crítico.

- Qué es un benchmark: preguntas, respuestas y una métrica
- Los más citados: conocimiento, matemática, código, agentes
- Saturación y contaminación: cuando el examen ya estaba en los datos
- Evaluación humana y arenas de comparación
- Modelos como jueces y sus sesgos
- Varianza: el mismo modelo con otra semilla o con otro prompt
- Evaluar tu propia aplicación está en Aplicaciones con IA

**Laboratorios**

- Leer una tabla de benchmarks con espíritu crítico: encuentra las diferencias que caben en el margen de error
- Un juez que prefiere la respuesta más larga: mide su sesgo con pares de respuestas

**La idea clave:** Un número de benchmark es una pista, no una garantía: la prueba que vale es la de tu caso.

### 10. Modelos abiertos y cerrados, tamaños, cuantización y costo

Cómo elegir un modelo: licencia, tamaño, memoria, velocidad y precio.

- Cerrados por API y abiertos con sus pesos: qué gana y qué pierde cada uno
- Licencias de modelos abiertos
- Parámetros y memoria: cuánto ocupa un modelo
- Cuantización: de 16 a 8 y 4 bits
- Mezcla de expertos: muchos parámetros, pocos activos
- Destilación: un modelo pequeño que imita a uno grande
- Costo por token, latencia y dónde correrlo: nube, servidor propio, portátil o teléfono

**Laboratorios**

- La calculadora de memoria y costo: elige tamaño, precisión y contexto y mira la memoria de GPU y el costo por millón de tokens
- El mismo modelo en 16, 8 y 4 bits: respuestas, velocidad y memoria comparadas

**La idea clave:** Usar el modelo más pequeño que resuelva el caso, y subir solo cuando haga falta.

---

# Del texto a los números: tokenización

*Escribes «¿De qué color es el cielo?» y, antes de que el modelo piense nada, un programa sencillo la parte en pedazos y cambia cada pedazo por un número. Ese primer paso decide cuánto pagas, cuánto cabe en una conversación y por qué un modelo brillante no sabe contar las «r» de una palabra.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html.

## La pregunta que recorre el curso

Este curso sigue una sola pregunta de punta a punta: **«¿De qué color es el cielo?»**. La vamos a ver entrar al modelo, convertirse en números, pasar por las capas que la relacionan consigo misma y salir como una respuesta: «El cielo es azul.». Cada capítulo da un paso más hacia adentro.

Para que los números se puedan calcular a mano, el curso usa además un modelo de juguete al que llamaremos **Colibrí**. Tiene un vocabulario de solo 32 pedazos de texto, vectores de 4 números y unas pocas capas. Un modelo real tiene cientos de miles de pedazos, vectores de miles de números y decenas de capas, pero hace exactamente las mismas operaciones. Lo que aprendas con Colibrí vale para los grandes.

> **Imagínalo así.** Piensa en una carta que viaja por correo. Antes de que alguien la lea, pasa por una máquina clasificadora que no entiende nada del contenido: solo la pesa, le pone un código y la manda por la cinta correcta. La tokenización es esa máquina. No sabe de colores ni de cielos; solo parte el texto y le pone números. Pero si la máquina etiqueta mal, todo lo que viene después trabaja con una etiqueta equivocada.

*Diagrama: **El viaje de la pregunta: el mapa del curso.** Sigue la fila de arriba de izquierda a derecha. La pregunta se parte en tokens (capítulo 1), cada token se cambia por un vector (capítulo 2), los vectores pasan por la atención y las capas del Transformer (capítulo 3), y a la salida se calcula qué token sigue y se elige uno (capítulo 6). La flecha punteada de arriba es la clave de todo: cada token generado se agrega a la entrada y el ciclo se repite hasta terminar la respuesta. En la fila de abajo, el entrenamiento (capítulos 4 y 5) fija los números de la tabla y de las capas; las imágenes entran como tokens (capítulo 7); el razonamiento genera pasos antes de responder (capítulo 8); y al final se evalúa y se elige un modelo (capítulos 9 y 10). Los colores se repiten en todo el curso: ámbar para texto y tokens, verde para vectores, azul para atención y capas, magenta para la salida y violeta para el entrenamiento.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-diagrama-1))

## Por qué no letras ni palabras completas

Un modelo de lenguaje es, por dentro, una gran cuenta con números. No puede recibir letras: necesita que alguien convierta el texto en una lista de números enteros. A cada pedazo de texto que el modelo reconoce se le llama **token** (*token*, ficha o pieza), y a la lista de todos los tokens que conoce, **vocabulario** (*vocabulary*). El programa que parte el texto y le asigna a cada pedazo su número es el **tokenizador** (*tokenizer*). Ese número es el **identificador del token** (*token ID*).

Hay dos formas obvias de partir el texto, y las dos fallan.

**Por letras.** El vocabulario sería pequeño: las letras, los dígitos, los signos. Nunca aparecería una palabra que no se pueda escribir. Pero las secuencias se vuelven muy largas: «¿De qué color es el cielo?» son 26 caracteres. Como verás en el capítulo 3, el costo de procesar una secuencia crece más rápido que su largo, y además el modelo tendría que aprender desde cero que «c-i-e-l-o» forma una idea.

**Por palabras completas.** La pregunta quedaría en 8 pedazos (contando «¿» y «?»), mucho mejor. Pero el vocabulario explota: «cielo», «cielos», «cielito», «celeste», cada conjugación de cada verbo, cada nombre propio, cada error de tipeo, cada palabra de cada idioma. Haría falta un vocabulario de millones de entradas y, aun así, cualquier palabra nueva quedaría como **desconocida** (*unknown*, el famoso `<unk>`): el modelo no la vería.

La solución que usan todos los modelos actuales está en el medio: **subpalabras** (*subwords*). Las palabras frecuentes quedan enteras («␣cielo» es un solo token), las raras se arman con pedazos («␣ciel» + «ito») y, en el peor caso, se cae a letras o a bytes sueltos. El vocabulario queda en un tamaño fijo, de unas decenas a unos cientos de miles de tokens, y no existe la palabra imposible.

*Diagrama: **Letras, palabras o pedazos.** Cada fila parte la misma pregunta con un criterio distinto. Mira tres columnas: cuántos tokens salen, qué tan grande tiene que ser el vocabulario y qué pasa con una palabra que nunca apareció, «cielito». Las letras dan secuencias largas, las palabras dejan afuera lo nuevo, y las subpalabras (abajo, en ámbar) logran secuencias cortas con un vocabulario fijo. El símbolo ␣ marca un espacio: en la mayoría de los tokenizadores el espacio viaja pegado al principio de la palabra.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-diagrama-2))

Fíjate en un detalle que confunde al principio: «␣cielo» y «cielo» son tokens distintos. El primero lleva el espacio adelante y aparece en medio de una oración; el segundo aparece al principio de una línea o pegado a otro signo. Para el modelo son dos números diferentes, y tiene que aprender que significan lo mismo.

> **Laboratorio interactivo: El tokenizador en vivo**
>
> Escribe cualquier texto y mira cómo lo parte un tokenizador BPE real, entrenado para este curso con texto en inglés, código y español. Cada recuadro es un token y el número de abajo es su identificador. Mueve «Fusiones aprendidas» hacia la izquierda: con menos fusiones, el vocabulario es más chico y los tokens se rompen en pedazos. Prueba los botones de ejemplo y fíjate en los recuadros rayados: son bytes sueltos.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-lab-1

## BPE: unir los pares más frecuentes

¿Cómo decide el tokenizador qué pedazos merecen ser tokens? El método más usado se llama **BPE** (*Byte Pair Encoding*, codificación por pares de bytes). Nació en 1994 como un algoritmo de compresión de datos y en 2015 Rico Sennrich y sus colegas lo adaptaron para traducir con redes neuronales. La familia GPT lo usa desde el primer GPT (2018), GPT-2 (2019) lo llevó a trabajar con bytes y hoy lo usa la mayoría de los modelos.

> **Imagínalo así.** Imagina que tomas apuntes en clase y te cansas de escribir siempre las mismas letras juntas. Primero inventas un signo para «qu», porque aparece en todas partes. Después uno para «que», y luego uno para «porque». Al final del semestre tienes una lista de abreviaturas ordenada por utilidad: las primeras que inventaste son las que más ahorran. BPE hace eso, pero contando en vez de adivinar.

El algoritmo tiene dos fases. En el **entrenamiento**, que se hace una sola vez sobre un corpus enorme:

1. Se empieza con un vocabulario mínimo: todas las letras que aparecen o, en los tokenizadores modernos, los 256 valores posibles de un byte.
2. Se cuentan todos los pares de tokens vecinos en el corpus.
3. El par más frecuente se une en un token nuevo, se agrega al vocabulario y se anota la regla.
4. Se repite desde el paso 2 hasta llegar al tamaño de vocabulario elegido.

En el **uso**, con cada texto nuevo, se parte en letras o bytes y se aplican las reglas aprendidas en el mismo orden en que se aprendieron. No se vuelve a contar nada: el tokenizador es la lista ordenada de fusiones.

Un detalle importante: antes de contar, el texto se **pretokeniza** (*pre-tokenization*): se corta en palabras, números y signos con una expresión regular, y las fusiones nunca cruzan de una palabra a otra. Así «el␣cielo» no puede volverse un solo token, aunque aparezca mucho.

*Diagrama: **BPE en dos fases.** A la izquierda, el entrenamiento: un ciclo de contar pares, unir el más frecuente y repetir hasta llenar el vocabulario. El resultado es una lista ordenada de reglas. A la derecha, el uso: la palabra «␣cielo» empieza como seis piezas y las reglas, aplicadas en orden, la funden en un solo token. Las reglas son las que aprende el laboratorio 3 con el párrafo del cielo; las reglas 3 y 4 («es» y «␣es») no tocan esta palabra.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-diagrama-3))

> **Laboratorio interactivo: Entrena un BPE de juguete**
>
> El vocabulario empieza con las letras del párrafo. Pulsa «Siguiente fusión» y mira tres cosas: qué par era el más frecuente (1), qué token nuevo entró al vocabulario (2) y cómo el texto queda partido en menos pedazos (3). Con el párrafo del cielo, la quinta, sexta y séptima fusión arman «␣cielo». Cambia a «Palabras con la misma raíz» y mira cómo aparecen solos «␣cant», «␣nad», «␣jug» y «ando»: raíces y terminaciones que nadie programó.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-lab-3

Con el párrafo de juguete, la primera fusión une «e» y «l» porque el par aparece 12 veces; después de 7 fusiones, el texto pasa de 128 a 80 tokens. Un tokenizador real hace lo mismo sobre miles de millones de palabras, y por eso sus primeros tokens nuevos son «␣the», «␣de», «ing» o «ción»: los pedazos que más se repiten en su corpus.

## WordPiece, SentencePiece y los tokenizadores por bytes

BPE no es el único método. Vale la pena reconocer tres nombres, porque aparecen en la documentación de cualquier modelo:

- **WordPiece** (pieza de palabra), el tokenizador de BERT (2018) y sus derivados. Se parece a BPE, pero en vez de unir el par más frecuente une el que más aumenta la probabilidad del corpus según un modelo de lenguaje simple. Marca con `##` los pedazos que continúan una palabra: «jugadores» puede quedar como `jug`, `##adores`. BERT usa un vocabulario de unos 30.000 tokens.
- **SentencePiece** (pieza de oración), una biblioteca de Google (2018) que trata el texto como una secuencia cruda de caracteres, sin suponer que las palabras se separan con espacios. Por eso sirve igual para japonés o chino, que no usan espacios. Convierte el espacio en un símbolo visible, «▁», y puede entrenar BPE o un método llamado **Unigram** (unigrama), que empieza con un vocabulario grande y va quitando los tokens que menos sirven. Lo usaron T5 y las primeras versiones de Llama.
- **BPE por bytes** (*byte-level BPE*), el de GPT-2 en adelante. Su vocabulario base son los 256 bytes posibles, así que cualquier texto en cualquier idioma, con emojis o con símbolos raros, se puede tokenizar sin `<unk>`: en el peor caso cae a bytes sueltos. El tokenizador del laboratorio 1 es de este tipo.

> **En la práctica.** Cada modelo trae su tokenizador, y no son intercambiables. El identificador 16 en Colibrí es «␣cielo»; en otro modelo es cualquier otra cosa. Por eso un modelo de un proveedor no puede leer los identificadores de otro, y por eso, al bajar un modelo abierto, el tokenizador viene en un archivo propio (por ejemplo `tokenizer.json` en los repositorios de Hugging Face) junto a los pesos. Cambiar de tokenizador equivale a cambiar de idioma: el modelo habría que reentrenarlo.

## El vocabulario y los tokens especiales

Además de los pedazos de texto, todo vocabulario tiene **tokens especiales** (*special tokens*): identificadores que no corresponden a texto escrito, sino que marcan estructura. Los más comunes son el de **inicio de secuencia** (*beginning of sequence*), el de **fin de secuencia** (*end of sequence*), el de **relleno** (*padding*, para igualar el largo de varios textos procesados juntos) y los que separan los turnos de una conversación.

Los modelos de chat dependen de ellos. Cuando escribes en una aplicación, el modelo no recibe tu pregunta suelta: recibe una **plantilla de chat** (*chat template*) que envuelve cada mensaje con tokens que dicen quién habla. Los nombres cambian de un modelo a otro: GPT-2 tenía un solo especial, `<|endoftext|>`; BERT usa `[CLS]`, `[SEP]` y `[MASK]`; Llama 3 usa marcas como `<|start_header_id|>` y `<|eot_id|>` (fin de turno). La idea es la misma en todos. Y el token de fin cumple un papel decisivo: cuando el modelo lo genera, la respuesta termina.

*Diagrama: **El vocabulario de Colibrí y la conversación como la ve el modelo.** Arriba, los 32 tokens del modelo de juguete con su identificador. Los cuatro primeros, con borde punteado, son especiales. Hay palabras enteras (16 «␣cielo», 21 «␣azul»), signos y dos palabras partidas a propósito: «␣oscuro» se escribe 26 + 27 («␣os» + «curo») y «␣celeste», 28 + 29. Abajo, la conversación completa: la pregunta son los identificadores 4, 8, 10, 11, 12, 13, 16 y 5, y la respuesta, 9, 16, 12, 21 y 6. Con las marcas de inicio, turno y fin, el modelo recibe 17 números.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-diagrama-4))

El tamaño del vocabulario es una decisión de diseño con costos de los dos lados. Un vocabulario grande deja secuencias más cortas (cada token cubre más texto), pero el modelo necesita una fila de números por cada token, como verás en el capítulo 2, y la última capa tiene que calcular una probabilidad para cada uno, como verás en el capítulo 6. La tendencia de los últimos años fue crecer: unos 50.000 tokens en GPT-2 (2019), unos 100.000 en GPT-4 (2023) y alrededor de 128.000 a 200.000 en varios modelos de 2024, en buena parte para cubrir mejor otros idiomas.

## Idiomas, números y código: quién gasta más tokens

Un tokenizador aprende sus fusiones de su corpus de entrenamiento. Si ese corpus es mayormente inglés, las primeras fusiones son para el inglés: «␣the», «␣and», «tion». El español llega más tarde a la fila y le tocan menos fusiones. Resultado: la misma idea, escrita en español, se parte en más pedazos.

Hay una segunda razón, más silenciosa: los bytes. En UTF-8, la codificación de texto de la web, las letras sin tilde ocupan un byte, pero «á», «é», «ñ», «¿» o «¡» ocupan dos, y un emoji, cuatro o más. Un tokenizador por bytes que no aprendió a juntar esos pares los deja como dos tokens sueltos, que son pedazos sin significado.

El efecto no es menor. Un estudio de 2023 (Petrov y otros) midió que, para decir lo mismo, algunos idiomas necesitan varias veces los tokens del inglés con los tokenizadores de esa época. El español sale relativamente bien parado entre los idiomas grandes, pero aun así suele pagar más. Con los vocabularios grandes y multilingües más recientes la brecha se achica, aunque no desaparece.

> **Laboratorio interactivo: La misma frase en español, en inglés y en código**
>
> Elige un juego de textos que dicen lo mismo (puedes editarlos) y mira cuántos tokens gasta cada uno. Las curvas muestran cómo cambia la cuenta según cuántas fusiones tiene el vocabulario. Mira dónde se separan las curvas: con 0 fusiones todo se lee casi letra por letra; con miles de fusiones, el idioma que dominaba el corpus de entrenamiento queda más comprimido.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html#01-lab-2

Los números tienen su propia historia. Algunos tokenizadores parten las cifras de a una («2», «0», «2», «6»); otros, en grupos de hasta tres («202», «6»), que es lo que hace el del laboratorio 1. Hay modelos cuyo tokenizador, en su momento, partía los números en grupos irregulares según lo que se repetía en el corpus, de modo que «1999» podía ser un token y «1998», dos. Para un modelo que tiene que sumar, eso es como hacer cuentas con números escritos en bloques de tamaños distintos.

El código gasta según su estilo. La indentación con espacios, los nombres largos de variables y los signos (`{`, `}`, `"`, `:`) suman tokens. Los tokenizadores pensados para programar aprenden fusiones para bloques de espacios y palabras como `return` o `self`, y eso hace que el mismo programa cueste mucho menos.

### Práctica (en la terminal): Cuántos bytes ocupa cada letra

Vas a medir con Python, solo con la biblioteca estándar, por qué las tildes y los signos de apertura pesan más en un tokenizador por bytes. Guarda este programa como `bytes_por_letra.py`:

```
frases = {
    "español": "¿De qué color es el cielo?",
    "inglés": "What color is the sky?",
    "emoji": "El cielo 🌤️",
}
for idioma, frase in frases.items():
    b = frase.encode("utf-8")
    print(f"{idioma}: {len(frase)} caracteres, {len(b)} bytes")
    for letra in frase:
        n = len(letra.encode("utf-8"))
        if n > 1:
            print(f"   «{letra}» ocupa {n} bytes: {letra.encode('utf-8').hex(' ')}")
```

```
# Windows
python bytes_por_letra.py

# macOS y Linux
python3 bytes_por_letra.py
```

1. Ejecuta el programa y anota cuántos bytes de más tiene cada frase.
2. Pega en el laboratorio 1 la frase en español con 0 fusiones: cuenta los tokens y compáralos con los bytes.
3. Agrega una frase tuya con «ñ», «ü» y «¡» y vuelve a correrlo.

**Qué observar:** «¿» y «é» ocupan 2 bytes cada uno (`c2 bf` y `c3 a9`), así que la pregunta del curso tiene 26 caracteres y 28 bytes, mientras la inglesa tiene 22 de ambos. Con 0 fusiones, el tokenizador por bytes da exactamente un token por byte. El emoji de sol con nube ocupa 4 bytes y el selector que lo acompaña, 3 más: si el vocabulario no los aprendió, son 7 tokens para un solo dibujo.

## Errores que nacen en el tokenizador: contar letras, invertir palabras, aritmética

Algunas fallas famosas de los modelos de lenguaje no son de inteligencia, sino de vista. El modelo no ve letras: ve tokens.

- **Contar letras.** «¿Cuántas "r" tiene "ferrocarril"?» Para ti son 11 letras a la vista. Para el modelo, con el tokenizador del laboratorio 1, son los pedazos «fer», «ro», «car», «r», «il». Para contar las «r» tiene que saber, de memoria, qué letras hay dentro de cada pedazo. Lo aprende a medias, de haber visto palabras deletreadas en su corpus. El caso más citado fue «¿cuántas "r" tiene "strawberry"?», que muchos modelos de 2023 y 2024 respondían mal.
- **Invertir palabras.** Escribir «cielo» al revés exige separar letras que el modelo recibió fundidas en un solo token. Una técnica conocida para ayudarlo es pedirle que primero deletree la palabra con espacios o guiones («c-i-e-l-o»): así cada letra queda en su propio token.
- **Aritmética.** Si «124245» llega como «124» y «245», y otro número de seis cifras llega partido de otra forma, las columnas de unidades, decenas y centenas no quedan alineadas entre un número y otro. Por eso varios modelos recientes parten los números en cifras sueltas, y por eso los sistemas serios le dan al modelo una calculadora como herramienta en lugar de pedirle cuentas largas.
- **Espacios y mayúsculas.** «␣Cielo», «␣cielo», «cielo» y «CIELO» pueden ser cuatro tokens distintos o partirse de cuatro formas diferentes. Un cambio de formato que para ti es invisible cambia los números que recibe el modelo.

> **Imagínalo así.** Es como pedirle a alguien que cuente las letras de un texto que solo puede leer en taquigrafía. Ve los signos de las sílabas, no las letras. Puede responder bien si se acuerda de cómo se escribe cada signo, pero la pregunta va en contra de lo que tiene delante.

### Práctica (en el navegador): Compara tokenizadores reales

Vas a ver cómo parten el mismo texto los tokenizadores de modelos reales, sin registrarte. Abre el [Tokenizer Playground](https://huggingface.co/spaces/Xenova/the-tokenizer-playground) de Hugging Face, que corre los tokenizadores dentro de tu navegador, o [Tiktokenizer](https://tiktokenizer.vercel.app), que muestra los de OpenAI.

1. Pega «¿De qué color es el cielo?» y anota cuántos tokens da cada tokenizador que ofrezca la página (por ejemplo, el de GPT-4 y el de Llama 3).
2. Pega «What color is the sky?» y compara.
3. Pega «ferrocarril», «Ferrocarril» y «FERROCARRIL», cada una en su línea, y mira cómo cambia la partición.
4. Pega «1998 1999 2026 123456789» y mira cómo se agrupan las cifras.

**Qué observar:** cada tokenizador da una cuenta distinta para la misma frase, porque cada uno aprendió sus fusiones de su propio corpus. Los más nuevos, con vocabularios de 100.000 a 200.000 tokens, suelen partir el español en menos pedazos que los viejos. Las mayúsculas suelen romper una palabra en más tokens, y los números se agrupan según la regla de cada uno. Las páginas pueden cambiar la lista de tokenizadores que ofrecen.

## Tokens y costo: lo que se cobra y lo que cabe en el contexto

El token no es solo un detalle técnico: es la unidad de medida de todo. Tres cosas se cuentan en tokens.

**Lo que se cobra.** Los proveedores de modelos por API cobran por millón de tokens, con un precio para los tokens de entrada (lo que envías: instrucciones, documentos, historial de la conversación) y otro, normalmente varias veces mayor, para los de salida (lo que genera el modelo). Si tu texto en español gasta un 30 % más de tokens que el mismo texto en inglés, pagas un 30 % más por lo mismo. Cómo se calcula y se controla ese costo en una aplicación está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html).

**Lo que cabe.** Cada modelo tiene una **ventana de contexto** (*context window*): el máximo de tokens que puede considerar a la vez, sumando la entrada y la salida. GPT-3 (2020) tenía 2.048; en 2025 son comunes ventanas de cientos de miles de tokens, y algunos modelos anuncian un millón o más. Todo lo que no cabe, el modelo no lo ve. Por qué es caro agrandar esa ventana se explica en el capítulo 3.

**Lo que tarda.** El modelo genera la respuesta de a un token por paso. Más tokens de salida son más pasos y más espera. Una regla práctica para el inglés es que un token equivale a unas tres cuartas partes de una palabra, unos cuatro caracteres; para el español conviene suponer algo menos de texto por token.

> **Un caso real.** Un equipo que armaba un asistente en español calculó su presupuesto con la regla de «cuatro caracteres por token» que leyó en una documentación en inglés. Al medir con el tokenizador real del modelo, sus instrucciones de sistema, escritas en español con muchas tildes y signos de apertura, ocupaban bastante más de lo previsto, y se repetían en cada llamada. La corrección no fue traducir al inglés, sino medir antes de presupuestar: contar los tokens con el tokenizador del modelo elegido, acortar las instrucciones repetidas y vigilar la cuenta de tokens de entrada en cada llamada.

### Práctica (en la terminal): Cuenta los tokens que de verdad recibe un modelo local

Vas a preguntarle a un modelo que corre en tu computadora cuántos tokens leyó, primero con tu texto solo y después con la plantilla de chat. Necesitas [Ollama](https://ollama.com) (gratuito y sin cuenta) y un modelo pequeño; cualquiera sirve, aquí usamos `llama3.2:1b` (unos 1,3 GB). Descárgalo con:

```
ollama pull llama3.2:1b
```

Guarda este programa como `contar_tokens.py` (usa solo la biblioteca estándar de Python):

```
import json, urllib.request

def contar(texto, crudo):
    cuerpo = {"model": "llama3.2:1b", "prompt": texto, "raw": crudo,
              "stream": False, "options": {"num_predict": 1}}
    pedido = urllib.request.Request("http://localhost:11434/api/generate",
                                    data=json.dumps(cuerpo).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido) as r:
        return json.load(r).get("prompt_eval_count")

for texto in ["¿De qué color es el cielo?", "What color is the sky?"]:
    print(f"{texto!r}: {contar(texto, True)} tokens solo el texto, "
          f"{contar(texto, False)} con la plantilla de chat")
```

```
# Windows
python contar_tokens.py

# macOS y Linux
python3 contar_tokens.py
```

1. Ejecuta el programa y anota las cuatro cifras.
2. Resta: la diferencia entre «con la plantilla» y «solo el texto» son los tokens especiales y de formato que el modelo agrega a cada mensaje.
3. Cambia las frases por un párrafo tuyo en español y su traducción al inglés, y compara.

**Qué observar:** `prompt_eval_count` es la cantidad de tokens de entrada que el modelo procesó. Con `raw` en `true`, Ollama no aplica la plantilla; con `false`, envuelve tu texto con las marcas de turno del modelo y la cuenta sube varias decenas, porque las plantillas recientes incluyen encabezados de sistema. La frase en español debería dar algunos tokens más que la inglesa. Si repites exactamente el mismo pedido, Ollama puede reutilizar lo ya leído y la cifra puede bajar; cambia una letra para forzar una lectura nueva.

## La idea clave

El modelo ve tokens, no letras: muchas de sus rarezas se explican mirando cómo se partió el texto. El tokenizador es un programa simple y fijo, entrenado aparte con BPE u otro método, que decide cuánto cuesta cada texto, cuánto cabe en la ventana de contexto y qué cosas el modelo tiene difíciles de ver, como las letras de una palabra o las cifras de un número. La pregunta del curso ya es una lista de 8 números; en el capítulo 2 cada uno se convierte en un vector.

## Pruébate

### Pruébate

- **¿Por qué los modelos no usan palabras completas como tokens?**
  Respuesta: Porque el vocabulario necesitaría millones de entradas (cada forma de cada palabra, nombres, errores, otros idiomas) y aun así toda palabra nueva quedaría como desconocida. Las subpalabras mantienen un vocabulario fijo y pueden armar cualquier palabra con pedazos.
- **En el entrenamiento de BPE, ¿qué se hace en cada paso?**
  Respuesta: Se cuentan los pares de tokens vecinos en el corpus, se une el par más frecuente en un token nuevo, se anota la regla y se repite hasta llegar al tamaño de vocabulario elegido.
- **¿Por qué un tokenizador por bytes nunca produce un token «desconocido»?**
  Respuesta: Porque su vocabulario base son los 256 valores posibles de un byte, y cualquier texto en UTF-8 se puede escribir con bytes; en el peor caso queda en bytes sueltos.
- **¿Para qué sirven los tokens especiales en un modelo de chat?**
  Respuesta: Marcan la estructura: el inicio y el fin de la secuencia y quién habla en cada turno. Cuando el modelo genera el token de fin, la respuesta termina.
- **Da dos razones por las que el español suele gastar más tokens que el inglés.**
  Respuesta: Los tokenizadores se entrenan con corpus donde el inglés es mayoría, así que sus fusiones favorecen al inglés; y las tildes, la «ñ» y los signos de apertura ocupan dos bytes en UTF-8, que pueden quedar como tokens sueltos.
- **¿Por qué a un modelo le cuesta contar las «r» de «ferrocarril»?**
  Respuesta: Porque no recibe letras sino pedazos como «fer», «ro», «car»; para contar tiene que recordar qué letras forman cada token, algo que solo aprendió de forma indirecta.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es UTF-8 y por qué usa entre uno y cuatro bytes por carácter, en lugar de un tamaño fijo?
   Pista: busca «UTF-8 variable width encoding» y la historia de Unicode.
2. ¿Qué fueron los «glitch tokens» como «SolidGoldMagikarp» y por qué un token que casi no aparece en el entrenamiento hace que el modelo se comporte de forma extraña?
3. ¿Qué es la «regularización de subpalabras» y por qué entrenar con varias particiones distintas de una misma palabra puede hacer más robusto a un modelo?
   Pista: busca el artículo de Taku Kudo de 2018 sobre «subword regularization».
4. ¿Existen modelos que trabajan directamente con bytes, sin tokenizador, y qué problema intentan resolver?
   Pista: busca «byte-level language model tokenizer-free».
5. ¿Por qué los proveedores cobran el token de salida varias veces más caro que el de entrada, si los dos son el mismo tipo de pedazo de texto?
   Pista: compara cómo se procesa la entrada (toda junta) con cómo se genera la salida (de a un token).

## Para saber más

### Para saber más

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) · el artículo que llevó BPE a los modelos de lenguaje (Sennrich y otros, 2015), en inglés
- [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) · cuántos tokens de más paga cada idioma (Petrov y otros, 2023), en inglés
- [Curso de NLP de Hugging Face: tokenizadores](https://huggingface.co/learn/llm-course/chapter6/1) · BPE, WordPiece y Unigram con código, en inglés
- [Mate para ML](https://aaramirez.github.io/mate/) · vectores y producto punto, que se usan desde el capítulo 2

---

# Embeddings y espacios semánticos

*La pregunta del curso ya es una lista de 8 números enteros, pero un número de lista no dice nada: el 16 no se parece al 17. En este capítulo cada token se convierte en un punto de un espacio donde lo parecido queda cerca, y buscar se vuelve medir distancias.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/02-embeddings.html.

## Un vector por token: la tabla de embeddings

Al final del capítulo 1, «¿De qué color es el cielo?» quedó convertida en la lista `[4, 8, 10, 11, 12, 13, 16, 5]`. Esos números son etiquetas, como el número de una butaca en el cine: la butaca 16 no se parece más a la 17 que a la 3. Si el modelo hiciera cuentas con las etiquetas, concluiría que «␣cielo» (16) está «cerca» de «␣mar» (17) solo porque alguien los numeró seguidos. Hace falta otra representación, una que guarde el significado.

> **Imagínalo así.** Piensa en una ficha de cata de vinos. En vez de darle a cada vino un número de catálogo, el catador le pone una nota del 0 al 1 en varias columnas: dulzor, acidez, cuerpo, notas frutales. Dos vinos con fichas parecidas se parecen al tomarlos, aunque sus números de catálogo no tengan nada que ver. Un **embedding** es la ficha de cata de un token: una lista de números donde cada columna mide algo.

Un **embedding** (*embedding*, incrustación o representación vectorial) es un **vector** (*vector*), una lista ordenada de números, que representa a un token. El modelo guarda todos en una **tabla de embeddings** (*embedding table* o *embedding matrix*): una fila por cada token del vocabulario y tantas columnas como la **dimensión** (*dimension*) elegida. Convertir los identificadores en vectores es solo buscar filas: el token 16 trae la fila 16. No hay cálculo, es una consulta.

En Colibrí, el modelo de juguete del curso, la tabla tiene 32 filas (su vocabulario) y 4 columnas. Para que se pueda leer, elegimos a mano qué mide cada columna: d1, cuánto tiene que ver con el color; d2, con el cielo y la naturaleza; d3, si es una palabra gramatical, como un artículo; d4, si marca una pregunta. Estas son las 8 filas de la pregunta del curso:

| Token | id | d1 color | d2 cielo | d3 gramatical | d4 pregunta |
|---|---|---|---|---|---|
| ¿ | 4 | 0,0 | 0,0 | 0,2 | 0,9 |
| De | 8 | 0,0 | 0,1 | 0,8 | 0,3 |
| ␣qué | 10 | 0,3 | 0,0 | 0,3 | 0,8 |
| ␣color | 11 | 0,9 | 0,2 | 0,0 | 0,3 |
| ␣es | 12 | 0,1 | 0,1 | 0,7 | 0,0 |
| ␣el | 13 | 0,0 | 0,1 | 0,9 | 0,0 |
| ␣cielo | 16 | 0,3 | 0,9 | 0,0 | 0,0 |
| ? | 5 | 0,0 | 0,0 | 0,1 | 1,0 |

Y estas, cuatro de la respuesta que aparecerá en el capítulo 6: «El» (9) = [0,0; 0,1; 0,9; −0,2], «␣azul» (21) = [1,0; 0,4; 0,0; 0,0], «␣gris» (22) = [0,8; 0,4; 0,0; 0,0] y «.» (6) = [0,0; 0,0; 0,3; −0,7]. La pregunta, entonces, entra al modelo como una matriz de 8 filas por 4 columnas. Esa matriz es lo que reciben las capas de atención del capítulo 3.

*Diagrama: **De identificadores a una matriz.** A la izquierda, los 8 identificadores de la pregunta. En el centro, la tabla de embeddings de Colibrí: 32 filas finas, una por token, con las 8 filas elegidas en verde. A la derecha, el resultado: la pregunta como una matriz de 8 × 4, con los números de cada fila; las celdas de 0,5 o más están resaltadas. Fíjate que «␣color» y «␣cielo» se destacan en las primeras dos columnas, y «¿» y «?» en la última.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-diagrama-1))

En un modelo real nadie elige las columnas. La tabla empieza con números al azar y el entrenamiento la ajusta, junto con el resto del modelo, para que prediga bien el siguiente token (capítulo 4). Las columnas que salen no tienen un nombre claro, y son muchas: 768 en GPT-2 pequeño, 4.096 en un modelo de 8.000 millones de parámetros como Llama 3 8B. Con un vocabulario de unos 128.000 tokens, esa tabla sola tiene más de 500 millones de números. Por eso el tamaño del vocabulario del capítulo 1 pesa.

> **En la práctica.** Puedes ver la dimensión de los embeddings de cualquier modelo abierto. Con Ollama, `ollama show llama3.2:1b` muestra, entre otros datos, `embedding length` (largo del embedding), `context length` (largo del contexto) y la **cuantización** (*quantization*), que se explica en el capítulo 10. En los repositorios de Hugging Face, el mismo dato aparece como `hidden_size` en el archivo `config.json`. Si no tienes nada instalado, busca ese archivo en la página de cualquier modelo abierto.

## Word2vec (2013) y la hipótesis distribucional

Si nadie le dice al modelo qué significa cada palabra, ¿de dónde saca el significado? De una idea de la lingüística de los años cincuenta, la **hipótesis distribucional** (*distributional hypothesis*): las palabras que aparecen en contextos parecidos tienen significados parecidos. El lingüista J. R. Firth lo resumió en 1957 con una frase muy citada: «conocerás una palabra por la compañía que tiene».

> **Imagínalo así.** Si en una fiesta ves a alguien que siempre está junto a la mesa de los quesos, conversa con los que hablan de vinos y se va cuando se acaba el tinto, puedes adivinar mucho de esa persona sin haber cruzado una palabra. Con las palabras pasa igual: «cielo» anda siempre con «azul», «nube», «sol» y «gris», y eso basta para ubicarla.

En 2013, Tomas Mikolov y su equipo en Google publicaron **word2vec** (de *word to vector*, palabra a vector), una forma barata de convertir esa idea en vectores a partir de miles de millones de palabras. La versión más conocida, **skip-gram** (salto de palabras), funciona así: se desliza una ventana por el texto; la palabra del centro intenta predecir a sus vecinas; cada acierto acerca un poco los vectores de las palabras que andan juntas y cada error los corrige. Para que no todo termine junto, se agregan **ejemplos negativos** (*negative sampling*): palabras al azar que no son vecinas, cuyos vectores se alejan.

*Diagrama: **Cómo aprende word2vec.** Sigue los pasos de arriba hacia abajo. ① Una ventana de dos palabras a cada lado se desliza por el texto. ② La palabra central, «cielo», intenta predecir que «el», «es» y «azul» están cerca, y que una palabra al azar como «préstamo» no lo está. ③ El ajuste acerca o aleja vectores y se repite millones de veces. El resultado, abajo: palabras con las mismas vecinas, como «cielo» y «mar», terminan con vectores parecidos. El ajuste usa el descenso de gradiente, que se explica en Aprendizaje profundo.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-diagrama-2))

Word2vec no fue el único: GloVe (2014, Stanford) llegó a vectores parecidos contando cuántas veces aparece cada par de palabras en todo el corpus. Hoy los modelos de lenguaje no usan word2vec: su tabla de embeddings se aprende junto con todo lo demás. Pero la idea de fondo es la misma, y es la que explica que un modelo «sepa» que el cielo y el mar se parecen sin que nadie se lo haya dicho. La red neuronal y el descenso de gradiente que hacen el ajuste se explican en [Aprendizaje profundo](https://aaramirez.github.io/aprendizaje-profundo/temario.html).

Para los laboratorios de este capítulo calculamos vectores de verdad con un corpus de juguete: 4.430 frases cortas en español sobre reyes, familias, animales, el cielo, el agua y el dinero. Contamos qué palabras aparecen a menos de tres posiciones de cada otra, transformamos esas cuentas con un método clásico equivalente en espíritu a word2vec (**PPMI**, *positive pointwise mutual information*, información mutua puntual positiva, seguida de una descomposición en valores singulares) y quedamos con 12 números por palabra. Nadie le dijo al método qué es un rey ni qué es un perro.

> **Laboratorio interactivo: Un mapa de palabras y frases**
>
> Escribe palabras o frases separadas por comas y mira dónde caen en el mapa. Cada punto de color es una palabra del corpus de juguete, agrupada por tema solo para que la veas; el método no conoce los grupos. Los términos que escribas aparecen en naranja, unidos con sus tres vecinos más parecidos. Prueba «Sinónimos»: «rey» y «monarca» caen uno encima del otro, y «perro» y «can» también, porque en el corpus aparecen en las mismas frases. Prueba «Una palabra que no conoce» para ver el límite de una tabla fija de palabras.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-lab-1

### Práctica (en el navegador): Explora un espacio de embeddings real

Vas a navegar por los vectores de word2vec de 10.000 palabras en inglés con el **Embedding Projector** de TensorFlow, que corre en el navegador y no pide registro. Abre [projector.tensorflow.org](https://projector.tensorflow.org/).

1. A la izquierda, deja el conjunto que viene cargado («Word2Vec 10K»). Espera a que aparezca la nube de puntos.
2. En el buscador de la derecha («Search»), escribe `sky`. Haz clic en la palabra y mira la lista de vecinos más cercanos con su distancia.
3. Repite con `blue`, `king` y `bank`.
4. Cambia la proyección de abajo a la izquierda entre «PCA», «t-SNE» y «UMAP», y mira cómo cambia la forma de la nube.

**Qué observar:** los vecinos de `sky` suelen ser palabras del clima y del paisaje, y los de `king`, otros títulos y nombres de la realeza. Los de `bank` son casi todos de finanzas, aunque en inglés la palabra también significa orilla (*river bank*): un vector por palabra queda dominado por su sentido más frecuente y mezcla los demás, igual que «banco» en el laboratorio 1. Las tres proyecciones dibujan nubes distintas porque aplastan 200 dimensiones en 3 de formas diferentes; la lista de vecinos, en cambio, se calcula en el espacio completo y no cambia.

## Aritmética de significados: rey − hombre + mujer

Word2vec se hizo famoso por un efecto que nadie había pedido. Si al vector de «rey» se le resta el de «hombre» y se le suma el de «mujer», el vector que resulta queda muy cerca del de «reina». Las diferencias entre vectores capturan relaciones: la flecha que va de «hombre» a «mujer» es parecida a la que va de «rey» a «reina», y a la que va de «padre» a «madre».

> **Imagínalo así.** Imagina un mapa de una ciudad donde cada barrio tiene su versión de cada negocio. Si caminas desde la panadería del barrio norte hasta la panadería del barrio sur, haces un recorrido. Si haces el mismo recorrido partiendo desde la farmacia del norte, llegas cerca de la farmacia del sur. En el espacio de los embeddings, «de masculino a femenino» o «de país a capital» son recorridos así: la misma flecha sirve desde distintos puntos de partida.

Hay dos detalles que las demostraciones suelen callar. El primero: el resultado casi nunca cae exactamente sobre «reina», sino cerca; se busca el vecino más próximo. El segundo: se excluyen de la búsqueda las tres palabras de la cuenta, porque si no, el vecino más cercano de «rey − hombre + mujer» suele ser el propio «rey». Las analogías funcionan bien para relaciones muy regulares (género, plural, país y capital) y mucho peor para otras.

> **Laboratorio interactivo: Aritmética de vectores**
>
> Elige una analogía o arma la tuya con los tres selectores. Cada fila de colores muestra los 12 números de un vector: verde para positivo, rojo para negativo, más intenso cuanto más grande. La última fila es el resultado de la cuenta, y abajo están las cinco palabras más cercanas con su similitud coseno. Prueba «padre − hombre + mujer» para ver una analogía que falla por poco, y «piloto − él + ella» para ver algo que el corpus enseñó sin querer.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-lab-2

Con los vectores de juguete, «rey − hombre + mujer» da «reina» con un coseno de 0,98, y «príncipe − niño + niña» da «princesa». Nada de eso se programó: salió de contar con qué palabras aparece cada palabra.

## Similitud coseno

Para hablar de «cerca» hace falta una medida. La más usada con embeddings es la **similitud coseno** (*cosine similarity*): el coseno del ángulo entre dos vectores. Si apuntan en la misma dirección, el coseno vale 1; si son perpendiculares, 0; si apuntan en direcciones opuestas, −1. Se calcula con el **producto punto** (*dot product*), que multiplica los vectores número a número y suma, dividido por el largo de cada uno:

$$
\cos(\mathbf{a},\mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert} = \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2}\,\sqrt{\sum_i b_i^2}}
$$

¿Por qué el ángulo y no la distancia en línea recta? Porque el largo de un vector suele reflejar cosas como la frecuencia de la palabra, no su significado. El coseno ignora el largo y solo mira hacia dónde apunta el vector. Si los vectores ya están **normalizados** (*normalized*), es decir, con largo 1, el coseno es simplemente el producto punto, y por eso muchas bases de datos de vectores normalizan todo al guardarlo. Si los vectores, el producto punto o el largo de un vector son nuevos para ti, están explicados en [Mate para ML](https://aaramirez.github.io/mate/).

*Diagrama: **El coseno es un ángulo.** A la izquierda, seis tokens de Colibrí dibujados en el plano de sus dos primeras columnas: color (horizontal) y cielo (vertical). Como sus otras dos columnas valen 0, el dibujo muestra el ángulo exacto. Los arcos rojos marcan tres pares: «␣azul» y «␣gris» casi no forman ángulo (0,997); «␣cielo» y «␣azul» forman un ángulo mediano (0,65); «␣azul» y «␣noche» quedan casi perpendiculares (0,02). A la derecha, la fórmula y la cuenta completa para «␣cielo» y «␣azul».* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-diagrama-3))

Esta misma operación, el producto punto entre vectores, es el corazón de la atención del capítulo 3: allí cada token calcula productos punto con todos los demás para decidir a cuáles mirar.

### Práctica (en la terminal): Calcula cosenos con los vectores de Colibrí

Vas a calcular con Python, solo con la biblioteca estándar, los vecinos más cercanos de algunos tokens de Colibrí. Guarda este programa como `coseno_colibri.py`:

```
import math

# Algunas filas de la tabla de embeddings de Colibrí (4 números por token)
tabla = {
    "␣cielo": [0.3, 0.9, 0.0, 0.0], "␣mar":   [0.4, 0.8, 0.0, 0.0],
    "␣noche": [-0.3, 0.8, 0.1, 0.0], "␣azul":  [1.0, 0.4, 0.0, 0.0],
    "␣gris":  [0.8, 0.4, 0.0, 0.0], "␣rojo":  [0.9, -0.1, 0.0, 0.0],
    "␣color": [0.9, 0.2, 0.0, 0.3], "␣el":    [0.0, 0.1, 0.9, 0.0],
    "¿":      [0.0, 0.0, 0.2, 0.9], "?":      [0.0, 0.0, 0.1, 1.0],
}

def coseno(a, b):
    punto = sum(x * y for x, y in zip(a, b))
    return punto / (math.hypot(*a) * math.hypot(*b))

for palabra in ["␣cielo", "␣azul", "?"]:
    otras = [(coseno(tabla[palabra], v), p) for p, v in tabla.items() if p != palabra]
    otras.sort(reverse=True)
    print(palabra, "->", ", ".join(f"{p} {c:.2f}" for c, p in otras[:3]))

print("cielo y azul:", round(coseno(tabla["␣cielo"], tabla["␣azul"]), 3))
```

```
# Windows
python coseno_colibri.py

# macOS y Linux
python3 coseno_colibri.py
```

1. Ejecuta el programa y compara el coseno de «␣cielo» y «␣azul» con la cuenta a mano del diagrama.
2. Cambia el vector de «␣noche» por `[-0.9, 0.0, 0.0, 0.0]` y vuelve a correrlo: ¿qué le pasa a su coseno con «␣azul»?
3. Multiplica por 10 todos los números de «␣mar» y confirma que sus cosenos no cambian.

**Qué observar:** los vecinos de «␣cielo» son «␣mar» (0,99), «␣noche» (0,77) y «␣gris» (0,71); los de «?», «¿» (0,99). El paso 2 da un coseno negativo, cercano a −0,9: vectores que apuntan en direcciones opuestas. El paso 3 muestra que el coseno ignora el largo: un vector diez veces más largo apunta igual.

## Embeddings de frases y documentos

Un vector por token sirve para el modelo por dentro. Pero muchas aplicaciones necesitan un vector por **frase** o por **documento**: para buscar textos por significado, agrupar reclamos parecidos o detectar duplicados. La forma más simple es promediar los vectores de las palabras. Funciona sorprendentemente bien para textos cortos, pero pierde el orden: «el perro muerde al hombre» y «el hombre muerde al perro» dan el mismo promedio.

Los **modelos de embeddings** (*embedding models*) actuales hacen algo mejor: pasan el texto completo por un Transformer como los del capítulo 3 y lo resumen en un solo vector, de unos cientos a unos pocos miles de números. Se entrenan con pares de textos que deberían quedar cerca (una pregunta y su respuesta, una frase y su traducción) y pares que deberían quedar lejos. El trabajo que popularizó esta idea fue Sentence-BERT (2019). Como se entrenan con traducciones, muchos de estos modelos son **multilingües** (*multilingual*): «¿De qué color es el cielo?» y «What color is the sky?» quedan casi en el mismo punto.

> **Laboratorio interactivo: Buscador semántico**
>
> Escribe una búsqueda y compara dos buscadores sobre los mismos 12 documentos. El de la izquierda cuenta palabras exactas en común. El de la derecha convierte la búsqueda y cada documento en vectores (el promedio de los vectores de sus palabras) y los ordena por similitud coseno. Prueba «monarca» o «can»: ningún documento tiene esas palabras, pero el buscador semántico encuentra los del rey y el perro. Prueba «banco» y luego «banco peces».
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-lab-3

Esta es la base de la **búsqueda semántica** (*semantic search*) y de la recuperación de documentos que usan los asistentes que responden con información de una empresa, conocida como **RAG** (*Retrieval-Augmented Generation*, generación aumentada con recuperación). Cómo se arma un RAG con una base de datos de vectores está en Aplicaciones con IA; aquí importa el porqué: buscar se vuelve medir ángulos.

### Práctica (en la terminal): Embeddings de frases con un modelo local

Vas a convertir cinco frases en vectores con un modelo de embeddings que corre en tu computadora y medir cuánto se parecen. Necesitas [Ollama](https://ollama.com) y el modelo `embeddinggemma` (unos 620 MB; cualquier modelo de embeddings sirve, por ejemplo `nomic-embed-text`):

```
ollama pull embeddinggemma
```

Guarda este programa como `embeddings_ollama.py` (solo biblioteca estándar):

```
import json, math, urllib.request

FRASES = [
    "¿De qué color es el cielo?",
    "What color is the sky?",
    "¿Por qué el cielo se ve azul de día?",
    "El banco me prestó dinero para la casa.",
    "Un banco de peces nadaba cerca del arrecife.",
]

cuerpo = {"model": "embeddinggemma", "input": FRASES}
pedido = urllib.request.Request("http://localhost:11434/api/embed",
                                data=json.dumps(cuerpo).encode("utf-8"),
                                headers={"Content-Type": "application/json"})
with urllib.request.urlopen(pedido) as r:
    vectores = json.load(r)["embeddings"]

def coseno(a, b):
    punto = sum(x * y for x, y in zip(a, b))
    return punto / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

print("dimensiones de cada vector:", len(vectores[0]))
for i, f in enumerate(FRASES[1:], start=1):
    print(f"{coseno(vectores[0], vectores[i]):.2f}  {f}")
print(f"{coseno(vectores[3], vectores[4]):.2f}  los dos «banco» entre sí")
```

```
# Windows
python embeddings_ollama.py

# macOS y Linux
python3 embeddings_ollama.py
```

1. Ejecuta el programa y anota cuántas dimensiones tiene cada vector.
2. Ordena las cuatro frases de mayor a menor parecido con la pregunta del curso.
3. Agrega una frase tuya que diga lo mismo que la pregunta con otras palabras y vuelve a correrlo.

**Qué observar:** el vector tiene cientos de números (768 con `embeddinggemma`). La traducción al inglés y la pregunta sobre por qué el cielo es azul quedan más cerca de la pregunta del curso que las frases sobre bancos, aunque compartan pocas palabras. Los dos «banco» quedan bastante lejos entre sí: el modelo leyó la frase completa y separó los dos sentidos. Las cifras exactas cambian de un modelo a otro.

## Embeddings contextuales: «banco» de peces y «banco» de dinero

La tabla de embeddings tiene un problema de fondo: da **un solo vector por token**. «Banco» tiene la misma fila en «el banco presta dinero» y en «un banco de peces». Ese vector es un promedio de todos sus sentidos y queda a mitad de camino, como viste en el laboratorio 1.

> **Imagínalo así.** Una palabra suelta es como una foto carné: sirve para identificar a alguien, pero no dice qué está haciendo. La misma persona en una foto en la playa y en otra en una oficina cuenta dos historias distintas. Los embeddings contextuales son la foto con el fondo: el mismo token, ubicado según lo que lo rodea.

La solución, que llegó con ELMo y BERT en 2018 y hoy está en todos los modelos de lenguaje, es que el vector de cada token **cambie según su contexto**. El vector de la tabla es solo el punto de partida. Después, capa tras capa, cada token mira a los demás tokens de la frase y mezcla en su vector algo de lo que ve. Al salir de las capas, el «banco» que estaba junto a «presta dinero» quedó cerca de los préstamos, y el que estaba junto a «de peces», cerca del agua. A estos vectores que dependen de la frase se los llama **embeddings contextuales** (*contextual embeddings*).

*Diagrama: **Embeddings fijos y contextuales.** Arriba a la izquierda, dos frases con «banco». ① La tabla le da el mismo vector a «banco» en las dos. ② Las capas de atención dejan que cada «banco» mire a sus vecinas. ③ En el espacio de la derecha, el punto gris es el «banco» de la tabla, a mitad de camino entre el dinero y el agua; las flechas azules muestran a dónde lo llevan las capas en cada frase. Es un dibujo esquemático: muestra la idea, no vectores calculados.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/02-embeddings.html#02-diagrama-4))

Cómo hace exactamente cada token para «mirar» a los demás es el tema del capítulo 3, la atención. Por ahora quédate con esto: la tabla de embeddings es el diccionario; las capas son la lectura de la frase.

## Sesgos que viven en el espacio

Si el significado sale de contar con qué palabras aparece cada palabra, el espacio aprende todo lo que esté en los textos, incluidos los prejuicios. En 2016, Tolga Bolukbasi y sus colegas mostraron que los vectores de word2vec entrenados con noticias resolvían «hombre es a programador como mujer es a…» con «ama de casa». Nadie lo programó: estaba en la frecuencia con que esas palabras aparecían juntas en millones de artículos.

El laboratorio 2 reproduce el efecto a escala de juguete. En el corpus, «piloto» y «recepcionista» no tienen género en español, pero aparecen con artículos desparejos: «el piloto» 9 de cada 10 veces, «la recepcionista» más de 8 de cada 10. Resultado: «piloto − él + ella» da «recepcionista». Y si medimos cada oficio sobre la dirección que va de «él» a «ella», «piloto» queda en −0,17, en el lado de «él», y «recepcionista» en +0,25, en el lado de «ella».

> **Un caso real.** Un equipo usó embeddings para ordenar hojas de vida según su parecido con la descripción de un puesto técnico. En las pruebas notaron que dos hojas de vida idénticas, salvo por actividades o palabras asociadas a un género, quedaban en posiciones distintas. El modelo no tenía ninguna regla sobre género: la asociación venía de los textos con que se entrenó. La corrección combinó tres cosas: quitar del texto los datos que no debían pesar, medir el sesgo con pares de hojas de vida que solo difieren en ese aspecto antes de cada cambio de modelo, y dejar la decisión final en manos de una persona.

Se han propuesto métodos para «quitar» el sesgo, como proyectar los vectores para borrar la dirección del género, pero los estudios posteriores mostraron que el sesgo suele quedar escondido en otras direcciones. La lección práctica es medir antes de confiar, con pruebas hechas para el caso. Cómo se audita un sistema de IA y qué responsabilidades legales y éticas implica está en [IA responsable](https://aaramirez.github.io/ia-responsable/temario.html).

## Lo que está en otros cursos

Antes de los embeddings, la forma clásica de convertir un texto en números era la **bolsa de palabras** (*bag of words*), que cuenta cuántas veces aparece cada palabra, y su versión ponderada **TF-IDF** (*term frequency–inverse document frequency*), que premia las palabras raras. Siguen siendo útiles y están en [Ciencia de datos](https://aaramirez.github.io/ciencia-de-datos/temario.html). Cómo se usan los embeddings en un producto, con una base de datos de vectores, fragmentos de documentos y citas, está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html).

## La idea clave

El significado como geometría: lo parecido está cerca y la búsqueda se vuelve medir distancias. Cada token se convierte en una fila de la tabla de embeddings; el entrenamiento acomoda esas filas para que las palabras que aparecen en contextos parecidos queden cerca; la similitud coseno mide qué tan cerca; y las capas del modelo mueven cada vector según su frase. La pregunta del curso ya es una matriz de 8 × 4. En el capítulo 3, cada una de esas 8 filas va a mirar a las otras 7.

## Pruébate

### Pruébate

- **¿Por qué el modelo no puede trabajar directamente con los identificadores de los tokens?**
  Respuesta: Porque son etiquetas arbitrarias: que «␣cielo» sea el 16 y «␣mar» el 17 no dice nada de su parecido. Hace falta un vector cuyos números guarden el significado.
- **¿Qué hace la capa de embeddings con el identificador 16?**
  Respuesta: Busca la fila 16 de la tabla de embeddings y la devuelve. Es una consulta, no un cálculo.
- **¿Qué dice la hipótesis distribucional y cómo la usa word2vec?**
  Respuesta: Que las palabras que aparecen en contextos parecidos tienen significados parecidos. Word2vec ajusta los vectores para que cada palabra prediga a sus vecinas en una ventana de texto, y así las palabras con vecinas parecidas terminan con vectores parecidos.
- **Dos vectores tienen similitud coseno 0. ¿Qué significa?**
  Respuesta: Que son perpendiculares: no comparten dirección, así que según esa medida no tienen relación. Con 1 apuntan igual y con −1, en direcciones opuestas.
- **¿Por qué un embedding de tabla no distingue el «banco» de dinero del «banco» de peces, y cómo lo resuelven los modelos actuales?**
  Respuesta: Porque la tabla da una sola fila por token, que mezcla todos los sentidos. Los modelos actuales usan embeddings contextuales: las capas de atención modifican el vector de cada token según las palabras que lo rodean.
- **¿De dónde salen los sesgos de un espacio de embeddings?**
  Respuesta: De los textos de entrenamiento: si ciertas palabras aparecen juntas con frecuencia, el método las acerca, aunque esa asociación sea un prejuicio y nadie la haya programado.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es la «maldición de la dimensionalidad» y cómo afecta a la búsqueda de vecinos cercanos en espacios de cientos de dimensiones?
   Pista: busca «curse of dimensionality nearest neighbor».
2. ¿Cómo encuentran las bases de datos de vectores a los vecinos más cercanos entre millones de vectores sin compararlos todos?
   Pista: busca «approximate nearest neighbor HNSW».
3. ¿Qué hacen t-SNE y UMAP para dibujar en 2D un espacio de cientos de dimensiones, y por qué las distancias grandes en sus dibujos no son confiables?
4. ¿Qué son los embeddings «Matryoshka» y por qué permiten recortar un vector a menos dimensiones sin volver a calcularlo?
   Pista: busca «Matryoshka representation learning».
5. ¿Qué es la descomposición en valores singulares (SVD) y por qué sirve para resumir una tabla de coocurrencias en pocos números por palabra?

## Para saber más

### Para saber más

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) · el artículo de word2vec (Mikolov y otros, 2013), en inglés
- [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) · explicación ilustrada de Jay Alammar, en inglés
- [Man is to Computer Programmer as Woman is to Homemaker?](https://arxiv.org/abs/1607.06520) · el estudio de los sesgos en word2vec (Bolukbasi y otros, 2016), en inglés
- [Sentence-BERT](https://arxiv.org/abs/1908.10084) · embeddings de frases con un Transformer (Reimers y Gurevych, 2019), en inglés

---

# Atención y el Transformer

*Después del capítulo 2, cada token de «¿De qué color es el cielo?» es un vector, pero un vector aislado: el de «cielo» es el mismo en cualquier frase. La atención es el mecanismo que deja que cada token mire a los demás y se cargue de contexto. Apilada en decenas de capas, forma el Transformer, la arquitectura de todos los modelos de lenguaje actuales.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html.

En el capítulo 2, la pregunta del curso, «¿De qué color es el cielo?», quedó convertida en ocho vectores, uno por token. Cada vector salió de una tabla: la fila de «cielo» es la misma en «el cielo está nublado» que en «cielo raso» o en «mi cielo, te extraño». Con eso el modelo sabe qué palabras hay, pero no qué dice la frase. Para responder «azul», el último token tiene que enterarse de que se pregunta por un **color** y de que el color es **del cielo**.

Este capítulo explica cómo se mezcla esa información, con Colibrí, el modelo de juguete del curso, y con un modelo real, Llama 3.2. La pieza central se llama **atención** (*attention*), y la arquitectura que la apila en capas se llama **Transformer** (*Transformer*, transformador; el nombre no se traduce). Todos los modelos de lenguaje que se usan hoy, abiertos o cerrados, son variantes de esta arquitectura, presentada en 2017 en el artículo «Attention Is All You Need».

## El problema que dejaron las redes recurrentes

Antes del Transformer, el texto se procesaba con **redes recurrentes** (*recurrent neural networks*, RNN): una red que lee un token, actualiza un vector de memoria y pasa ese vector al paso siguiente. Para leer la pregunta del curso, la red da ocho pasos en fila, y todo lo que sabe al final está comprimido en un solo vector. Cómo funcionan por dentro, la memoria que se desvanece y las compuertas de las LSTM están en [Aprendizaje profundo](https://aaramirez.github.io/aprendizaje-profundo/temario.html).

> **Imagínalo así.** Una red recurrente es el juego del teléfono descompuesto: cada persona escucha solo a la anterior y le pasa el mensaje a la siguiente. Si la primera dijo «color», el último jugador lo recibe después de muchas bocas y mezclado con todo lo demás. La atención es una mesa redonda: cuando a alguien le toca hablar, puede preguntarle directamente a cualquiera de los presentes.

Ese diseño tenía dos problemas:

1. **El cuello de botella de la memoria.** Una frase larga tenía que caber en un vector de tamaño fijo. Lo que se leyó al principio se iba borrando, y la relación entre dos palabras lejanas era difícil de aprender.
2. **El paso a paso.** Para calcular el paso 8 hacía falta el resultado del paso 7. No se podían procesar los tokens a la vez, y eso desperdiciaba las **GPU** (*Graphics Processing Units*, unidades de procesamiento gráfico), que son rápidas justamente porque hacen miles de cuentas en paralelo.

La atención resuelve los dos: cada token mira directamente a todos los demás, sin intermediarios, y todos los tokens hacen ese cálculo al mismo tiempo.

*Diagrama: **Red recurrente frente a atención.** Arriba, la red recurrente lee la pregunta un token por vez y pasa un único vector de memoria de un círculo al siguiente: lo que aportó «color» llega al signo «?» después de cuatro pasos. Abajo, con atención, el «?» se conecta directamente con todos los tokens anteriores; las líneas gruesas son las conexiones con más peso, hacia «color» y «cielo». Además, los ocho tokens calculan su atención a la vez.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-diagrama-1))

## La atención: cada token pregunta, los demás responden

La idea cabe en una frase: **el vector nuevo de cada token es un promedio ponderado de los vectores de los tokens que puede ver**, y los pesos dicen cuánto le interesa cada uno.

> **Imagínalo así.** Imagina una reunión de trabajo donde cada persona tiene una duda distinta. La encargada de compras escucha a todos, pero presta más atención a quien sabe de proveedores; el de finanzas, a quien habla de precios. Al terminar, cada uno sale con un resumen propio de la reunión: el mismo grupo, distinta atención, distinto resumen.

Toma el último token de «El cielo es…», justo antes de que el modelo escriba «azul». Para decidir qué viene, a «es» le sirve saber cuál es su sujeto. Si pudiera repartir 100 puntos de atención, pondría la mayoría en «cielo», algunos en «El» y casi nada en sí mismo. Su vector nuevo se arma con esas proporciones: mucho de lo que aporta «cielo», un poco de lo demás.

Tres detalles hacen que esto funcione en un modelo real:

- **Los pesos se calculan, no se programan.** Salen de comparar vectores, y la forma de comparar se aprende en el entrenamiento (capítulo 4). Nadie le dice al modelo que un verbo debe mirar a su sujeto.
- **Los pesos suman 1.** Se obtienen con **softmax** (*softmax*), una función que convierte una lista de puntajes cualesquiera en números positivos que suman 1: los puntajes altos se llevan casi todo y los bajos casi nada. Softmax vuelve a aparecer en el capítulo 6, a la salida del modelo.
- **Al generar, nadie mira el futuro.** Mientras el modelo escribe, los tokens siguientes todavía no existen. Por eso, en los modelos que generan, cada token mira solo hacia atrás. A esa regla se le llama **máscara causal** (*causal mask*).

> **Laboratorio interactivo: El mapa de atención de la pregunta**
>
> Cada fila es un token que pregunta y cada columna, un token que responde: el color de la celda es el peso, y cada fila suma 100 %. Elige una capa y una cabeza, toca un token y lee a quién atiende. Cambia la máscara a «bidireccional» y mira cómo se llenan las celdas de arriba a la derecha.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-lab-1

Fíjate en la cabeza «de qué trata la pregunta»: los tokens de la respuesta, «El cielo es», miran a «color» y a «cielo». Esa es la información que necesitan para elegir «azul» y no «grande» o «lejano». Los pesos de este laboratorio son de juguete, pero imitan patrones que los investigadores han encontrado en modelos entrenados: cabezas que miran al token anterior, cabezas que buscan la misma palabra más atrás y cabezas que descargan su atención en el primer token cuando no encuentran nada útil.

## Consultas, claves y valores

¿Cómo calcula «es» que «cielo» le interesa más que «El»? Cada token produce, a partir de su vector, tres vectores más pequeños con funciones distintas.

> **Imagínalo así.** Piensa en un buscador de una biblioteca. Tú escribes una **consulta**: «libros sobre el cielo». Cada libro tiene una **ficha** con su título y sus etiquetas. El buscador compara tu consulta con todas las fichas, y los libros cuyas fichas se parecen más suben en la lista. Pero lo que te llevas a casa no es la ficha: es el **contenido** del libro.

- La **consulta** (*query*, q) es lo que el token busca: «necesito a mi sujeto».
- La **clave** (*key*, k) es lo que cada token ofrece para ser encontrado: «soy un sustantivo».
- El **valor** (*value*, v) es lo que cada token entrega si lo eligen.

Cada uno se obtiene multiplicando el embedding $x$ del token (en Colibrí, su fila de 4 números del capítulo 2) por una matriz aprendida: $q = x\,W_Q$, $k = x\,W_K$ y $v = x\,W_V$. Después, el parecido entre la consulta de un token y la clave de otro se mide con el **producto punto** (*dot product*): se multiplican los números posición por posición y se suman. Si los dos vectores apuntan hacia el mismo lado, el resultado es grande; si apuntan a lados distintos, es pequeño o negativo. Qué es un producto punto y por qué mide parecido está en [Mate para ML](https://aaramirez.github.io/mate/).

Con todos los tokens juntos, las consultas forman una matriz $Q$, las claves una matriz $K$ y los valores una matriz $V$, y la atención completa es una sola fórmula:

$$
\text{Atención}(Q,K,V)=\text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

Se lee de adentro hacia afuera: $QK^{\top}$ compara cada consulta con cada clave; dividir por $\sqrt{d_k}$, la raíz del tamaño de los vectores, evita que los puntajes crezcan demasiado cuando los vectores son largos; softmax convierte cada fila de puntajes en pesos; y multiplicar por $V$ hace el promedio ponderado de los valores.

¿Por qué hace falta la división? Con vectores de 128 números, un producto punto suma 128 términos, y su tamaño típico crece con la raíz de esa cantidad. Puntajes muy grandes hacen que softmax le dé casi el 100 % a un solo token, y entonces el entrenamiento casi no puede corregir los pesos. Dividir por $\sqrt{d_k}$ devuelve los puntajes a un rango donde softmax todavía reparte.

*Diagrama: **La atención de «es», paso a paso.** ① Los tres tokens de «El cielo es», cada uno con su fila de la tabla de embeddings de Colibrí (color, cielo, gramatical, pregunta). ② Multiplicados por las matrices W_Q, W_K y W_V, dan su clave k y su valor v; «es», que es el que pregunta, también da su consulta q. ③ La consulta se compara con cada clave: el producto punto dividido por √2 da 0,18 para «El», 1,11 para «cielo» y 0,20 para «es». ④ Softmax los convierte en 22 %, 56 % y 22 %. ⑤ La salida es la suma de los valores con esos pesos: el vector nuevo de «es» queda con mucho de la columna «cielo»: ahora sabe de qué habla la frase.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-diagrama-2))

> **Laboratorio interactivo: La atención a mano, con tres tokens**
>
> Las matrices $X$, $W_Q$, $W_K$ y $W_V$ están a la vista, y las cuentas se rehacen con cada cambio. Elige qué token pregunta. Sube la intensidad de la consulta y mira cómo la atención se concentra en un solo token; bájala a cero y se reparte por igual. Gira la consulta hasta que apunte a la clave de «El». Quita la división por $\sqrt{d_k}$ y compara.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-lab-2

Dos consecuencias importantes salen de este cálculo. La primera: la atención **no tiene parámetros propios por token**. Las mismas tres matrices sirven para cualquier frase de cualquier largo, y por eso un modelo entrenado con textos cortos puede leer textos largos (hasta cierto punto, como se ve al final del capítulo). La segunda: todo son multiplicaciones de matrices, la operación que las GPU hacen más rápido. Esa es buena parte de la razón por la que el Transformer reemplazó a las redes recurrentes.

## Atención de varias cabezas

Una sola atención reparte un solo juego de pesos. Pero un token necesita varias cosas a la vez: su sujeto, la palabra anterior, de qué trata la pregunta, si hubo un signo de cierre. La solución es hacer varias atenciones en paralelo, cada una con sus propias matrices.

> **Imagínalo así.** Un comité que revisa un contrato no pone a una persona a leerlo todo. Una abogada busca las cláusulas de penalidad, un contador mira los montos y alguien de operaciones revisa los plazos. Cada uno lee el mismo documento con una pregunta distinta, y al final se juntan las notas de todos.

Eso es la **atención de varias cabezas** (*multi-head attention*). Cada **cabeza** (*head*) tiene sus propias $W_Q$, $W_K$ y $W_V$, que producen vectores más cortos. Colibrí tiene 2 cabezas de 2 números cada una, como la del laboratorio anterior, y repite el bloque en 2 capas con un contexto de 16 tokens. En Llama 3.2 3B, el vector de cada token tiene 3.072 números y hay 24 cabezas de 128 números cada una ($24 \times 128 = 3.072$). Cada cabeza calcula su atención; los 24 resultados se ponen uno al lado del otro y una matriz más, $W_O$, los mezcla en un solo vector de 3.072.

Algunas cabezas de modelos reales tienen funciones reconocibles, como las del laboratorio 1. Las más estudiadas son las **cabezas de inducción** (*induction heads*), que encuentran una repetición en el texto y copian lo que vino después. Pero la mayoría no tiene una función tan limpia: hacen mezclas que todavía no sabemos describir con palabras.

Los modelos recientes ahorran memoria con un truco: varias cabezas de consulta comparten las mismas claves y valores. Se llama **atención de consultas agrupadas** (*grouped-query attention*, GQA). En Llama 3.2 3B, las 24 cabezas de consulta comparten 8 juegos de claves y valores: las consultas siguen siendo distintas, pero se guardan tres veces menos claves y valores. La razón de ese ahorro aparece al final del capítulo.

### Práctica (en el navegador): Un Transformer real, abierto en el navegador

Vas a mirar por dentro GPT-2 small, un modelo de 2019 con 12 capas y 12 cabezas por capa, que corre entero en tu navegador. Necesitas una computadora; en el celular la página se ve, pero es incómoda.

1. Abre el Transformer Explainer del Georgia Institute of Technology: [poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/). Espera a que cargue el modelo.
2. Escribe una frase en inglés que termine a medias, por ejemplo `The color of the sky is` y pulsa **Generate**.
3. Haz clic en el bloque de atención y abre el detalle de consulta, clave y valor. Busca la matriz de pesos: es la misma de la fórmula de este capítulo.
4. Cambia de cabeza con el selector y compara los patrones: algunas miran al token anterior, otras al primero.
5. Mira al final la lista de tokens siguientes con su probabilidad.

**Qué observar:** la matriz de atención es triangular, porque el modelo solo mira hacia atrás. Cada cabeza tiene un patrón distinto, y en las primeras capas muchas cabezas descargan peso en el primer token. La predicción final sale del último token, como en el laboratorio 3 de este capítulo. El modelo es pequeño y viejo, así que sus respuestas son simples: lo que importa aquí es la mecánica.

## La posición: codificaciones sinusoidales y rotatorias

Hay un problema escondido en la fórmula de la atención: no sabe de orden. Si se cambian de lugar los tokens, cada uno recibe exactamente los mismos pesos, porque el producto punto no depende de dónde está cada vector. Para la atención pura, «el perro mordió al hombre» y «el hombre mordió al perro» son el mismo conjunto de palabras.

> **Imagínalo así.** Un montón de fotos sueltas de un viaje no cuenta la historia: hace falta saber cuál fue primero. Una forma es escribir la fecha en el dorso de cada foto. Otra, más ingeniosa, es fijarse en las sombras: si sabes cómo gira el Sol, comparando dos sombras sabes cuántas horas pasaron entre una foto y otra.

El Transformer de 2017 escribió «la fecha en el dorso». A cada embedding le sumó un vector que depende solo de la posición, hecho con senos y cosenos de distintas frecuencias: unos números cambian rápido de un token al siguiente y otros muy despacio, como las agujas de segundos, minutos y horas de un reloj. Se llama **codificación posicional sinusoidal** (*sinusoidal positional encoding*). Para la posición $p$ y el par de dimensiones $i$ de un vector de tamaño $d$:

$$
PE_{(p,\,2i)}=\sin\!\left(\frac{p}{10000^{2i/d}}\right),\qquad PE_{(p,\,2i+1)}=\cos\!\left(\frac{p}{10000^{2i/d}}\right)
$$

Los modelos actuales usan casi todos la segunda idea, la de las sombras: la **codificación posicional rotatoria** (*Rotary Position Embedding*, RoPE), propuesta en 2021. En lugar de sumar algo al embedding, gira la consulta y la clave de cada token un ángulo proporcional a su posición, dentro de cada capa. Como el producto punto entre dos vectores girados depende solo de la diferencia de ángulos, el puntaje entre dos tokens depende de **qué tan lejos están**, no de en qué posición absoluta cayeron. Esa propiedad ayuda a que el modelo trate igual una frase al principio o al final de un documento, y es la base de varias técnicas para estirar el contexto después del entrenamiento.

## El bloque del Transformer: atención, red densa, residuos y normalización

La atención mezcla información entre tokens, pero no es todo. Un Transformer apila muchos **bloques** (*blocks*) iguales, y cada uno tiene cuatro piezas.

> **Imagínalo así.** Imagina un expediente que pasa por 28 escritorios. En cada uno, primero se hace una reunión donde cada hoja del expediente pide datos a las demás (la atención). Después, cada hoja va sola donde un especialista que le agrega lo que sabe (la red densa). Nadie borra lo escrito antes: cada escritorio solo agrega notas al margen. Eso es el flujo residual.

1. **Atención de varias cabezas.** Mezcla información entre los tokens, como se vio arriba.
2. **Red densa** (*feed-forward network*, FFN, o *multilayer perceptron*, MLP). Una red neuronal pequeña que procesa **cada token por separado**: en Llama 3.2 3B, lleva el vector de 3.072 números a 8.192 y lo devuelve a 3.072. Tiene unos dos tercios de los parámetros del bloque, y los estudios de interpretabilidad sugieren que buena parte de los datos que el modelo «sabe» (que el cielo de día es azul, que París está en Francia) se guarda en estas redes.
3. **Conexión residual** (*residual connection*). La salida de la atención y la de la red densa no reemplazan al vector del token: **se le suman**. Así, el vector de cada token es un **flujo residual** (*residual stream*) que recorre todo el modelo y en el que cada pieza escribe un poco. Además, las sumas dejan que el entrenamiento llegue hasta las primeras capas sin que la señal se pierda (el porqué está en Aprendizaje profundo).
4. **Normalización** (*layer normalization*). Antes de cada subcapa, el vector se reescala para que sus números tengan un tamaño parecido. Sin esto, los valores crecen o se achican de una capa a otra y el entrenamiento se vuelve inestable. Llama usa una variante más simple llamada RMSNorm, y la coloca antes de cada subcapa; el Transformer de 2017 la ponía después.

El bloque se repite: 28 veces en Llama 3.2 3B, 32 en Llama 3.1 8B y 80 en Llama 3.1 70B. Abajo de todo está la tabla de embeddings del capítulo 2; arriba de todo, una última normalización y la capa de salida que da un puntaje por cada token del vocabulario (capítulo 6).

Con estas piezas queda fija la arquitectura de **Colibrí**, el modelo de juguete del curso, y se pueden contar todos sus números:

| Pieza de Colibrí | Tamaño | Parámetros |
|---|---|---|
| Tabla de embeddings | 32 tokens × 4 | 128 |
| Atención, por capa | 2 cabezas de 2: $W_Q$, $W_K$, $W_V$ de 4 × 4, más $W_O$ de 4 × 4 | 64 |
| Red densa, por capa | 4 → 16 neuronas → 4 | 128 |
| Normalizaciones, por capa | 2 × 4 | 8 |
| 2 capas | 2 × (64 + 128 + 8) | 400 |
| Normalización final | 4 | 4 |
| Salida | comparte la tabla de embeddings | 0 |
| **Total** |  | **532** |

La salida **comparte** (*weight tying*) la tabla de embeddings: para puntuar cada token del vocabulario, el modelo usa la misma fila de 4 números que lo representa a la entrada. Llama 3.2 hace lo mismo. Unos 530 parámetros contra 3.200 millones: la misma arquitectura, seis millones de veces más chica.

*Diagrama: **El bloque del Transformer.** Se lee de abajo hacia arriba. Los tokens (naranja) se vuelven embeddings (verde), y el flujo residual sube por la línea gruesa de la izquierda. Dentro del bloque punteado, que se repite 28 veces, cada subcapa lee el flujo, se normaliza, calcula (la atención y la red densa, en azul) y suma su resultado en los círculos «+». Arriba, la salida (rosa) da un logit por token. A la derecha, el detalle de la atención: 24 cabezas trabajan en paralelo, se concatenan y la matriz W_O las mezcla.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-diagrama-3))

> **Laboratorio interactivo: Recorre el Transformer con la pregunta del curso**
>
> Avanza con «Siguiente» desde el texto hasta la salida. En cada etapa mira la forma de los datos: cuántos tokens y cuántos números por token. En las capas, la «lente de logits» muestra qué token saldría si el modelo terminara ahí. Cambia a «La pregunta + El cielo es» y mira en qué capa aparece «azul».
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-lab-3

La técnica que usa el laboratorio se llama **lente de logits** (*logit lens*): se toma el flujo residual a mitad de camino y se lo pasa directamente por la capa de salida. En modelos reales muestra un patrón parecido al del laboratorio: en las primeras capas la predicción es casi la de un modelo que solo mira la palabra anterior, y la respuesta aparece y se afirma en las capas intermedias y finales.

### Práctica (en la terminal): La ficha técnica de un modelo real

Vas a leer la arquitectura de Llama 3.2 1B, el modelo de las prácticas del curso, tal como la guarda Ollama, un programa gratuito y sin registro para correr modelos en tu computadora (instálalo desde [ollama.com/download](https://ollama.com/download)). Si no lo descargaste en el capítulo 1, pesa 1,3 GB; cualquier otro modelo pequeño sirve.

```
ollama pull llama3.2:1b
ollama show llama3.2:1b
ollama show llama3.2:1b --verbose
ollama show llama3.2:3b --verbose
```

1. Con `ollama show`, anota la arquitectura, los parámetros, el largo del contexto y el largo de los embeddings.
2. Con `--verbose`, busca las líneas `llama.block_count`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `llama.feed_forward_length` y `llama.rope.freq_base`.
3. Divide el largo de los embeddings por la cantidad de cabezas: es el tamaño de cada cabeza.
4. Si tienes espacio para otros 2 GB, la última línea descarga la ficha de Llama 3.2 3B, el modelo que usa el texto de este capítulo, para comparar.

**Qué observar:** en Llama 3.2 1B, 16 bloques, 32 cabezas de consulta de 64 números y 8 de clave y valor (la atención de consultas agrupadas), embeddings de 2.048, red densa de 8.192 y una base de RoPE de 500.000; en el de 3B, 28 bloques, 24 cabezas, embeddings de 3.072. El contexto declarado es de 131.072 tokens. Son exactamente las piezas de este capítulo, con sus tamaños reales; Colibrí tendría 2 bloques, 2 cabezas y embeddings de 4. En otros modelos los nombres de las líneas cambian (`qwen2.block_count`, `gemma3.block_count`), pero las piezas son las mismas.

## Codificador, decodificador y solo decodificador: BERT frente a GPT

El Transformer de 2017 se diseñó para traducir y tenía dos mitades. Un **codificador** (*encoder*) leía la frase original completa, con atención en todas las direcciones. Un **decodificador** (*decoder*) escribía la traducción token por token, con máscara causal, y además consultaba al codificador con una **atención cruzada** (*cross-attention*): sus consultas buscaban entre las claves y valores de la frase original.

Al año siguiente, en 2018, aparecieron dos modelos que se quedaron cada uno con una mitad:

- **BERT** (*Bidirectional Encoder Representations from Transformers*), de Google, usó solo el codificador. Se entrenó tapando palabras al azar y adivinándolas mirando a los dos lados. Es excelente para entender: clasificar textos, detectar entidades y producir los embeddings de frases del capítulo 2. No sirve para generar texto largo.
- **GPT** (*Generative Pre-trained Transformer*), de OpenAI, usó solo el decodificador, sin atención cruzada. Se entrenó prediciendo el token siguiente, siempre mirando hacia atrás.

*Diagrama: **Tres arquitecturas, tres máscaras.** Cada cuadrícula es la matriz de atención de seis tokens: una celda llena significa que la fila puede mirar a esa columna. El codificador (BERT) llena toda la matriz. El solo decodificador (GPT, Llama y los modelos de chat) llena solo el triángulo de abajo: nadie mira el futuro. El de codificador y decodificador combina las dos y las une con atención cruzada.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-diagrama-4))

¿Por qué ganó el solo decodificador? Por tres razones prácticas. Su objetivo de entrenamiento, predecir el token siguiente, se puede aplicar a cualquier texto sin preparar nada, y escala bien con más datos y más cómputo (capítulo 4). El mismo modelo sirve para todas las tareas: traducir, resumir o clasificar se piden con instrucciones en el texto. Y la máscara causal permite reutilizar el trabajo ya hecho al generar, con la caché del capítulo 6. Los codificadores siguen vivos donde brillan: los modelos de embeddings y los clasificadores pequeños y rápidos suelen ser de tipo BERT.

## La ventana de contexto: su costo cuadrático y la economía del contexto

La **ventana de contexto** (*context window*) es la cantidad máxima de tokens que el modelo puede mirar a la vez: la pregunta, la conversación anterior, los documentos pegados y la respuesta que va escribiendo. Llama 3.2 declara 131.072 tokens; algunos modelos comerciales anuncian un millón o más.

> **Imagínalo así.** En una reunión de 4 personas, si cada una cruza unas palabras con cada otra, hay 6 conversaciones. Con 40 personas son 780, y con 400, casi 80.000. Agregar gente a la reunión no suma trabajo: lo multiplica.

La atención compara cada token con todos los demás, así que con $n$ tokens hay $n^2$ pares por cabeza y por capa. Duplicar el contexto cuadruplica ese trabajo. Por eso se dice que la atención tiene **costo cuadrático** (*quadratic cost*). Además, para no recalcular, el modelo guarda las claves y los valores de cada token ya procesado en cada capa, y esa memoria crece en línea recta con el contexto. Para modelos grandes y contextos largos, esa memoria llega a ocupar más que el propio modelo; de ahí el ahorro de la atención de consultas agrupadas.

*Diagrama: **El costo cuadrático de la atención.** A la izquierda, la matriz de atención de una cabeza para 1.000, 4.000, 16.000 y 128.000 tokens: cada vez que el contexto se multiplica por 4, los pares se multiplican por 16, y el último cuadrado no cabe en la figura. A la derecha, la memoria de claves y valores guardados, que crece en línea recta.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html#03-diagrama-5))

Los ingenieros han atacado el problema por varios lados: implementaciones como FlashAttention, que calculan la misma atención sin guardar la matriz completa en la memoria lenta de la GPU; ventanas deslizantes, donde cada token mira solo a los últimos miles; y técnicas para estirar RoPE más allá del largo con que se entrenó el modelo. Ninguna elimina la idea básica: **cada token de contexto cuesta**, en tiempo y en memoria.

Eso tiene una consecuencia económica directa. Pegar un manual entero en cada pregunta hace que cada respuesta sea más lenta y más cara, y no garantiza que el modelo use bien lo que está en el medio de un texto largo. Cuánto cuesta cada token en un producto y cuándo conviene recuperar solo los fragmentos relevantes está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html); aquí basta con el porqué: el contexto es un recurso que se paga al cuadrado.

> **En la práctica.** **El contexto no es gratis.** Un equipo prueba un asistente interno que responde preguntas sobre un reglamento de 200 páginas. La primera versión pega el reglamento completo, unos 100.000 tokens, en cada pregunta. Funciona, pero cada respuesta tarda varios segundos más y cuesta muchas veces lo que costaría la pregunta sola. La segunda versión busca primero las tres secciones relevantes y pega solo esas, unos 3.000 tokens. La respuesta sale más rápido, cuesta una fracción y, en sus pruebas, acierta igual o mejor, porque el modelo no tiene que encontrar la aguja en un pajar de 200 páginas.

## La idea clave

La atención: cada parte de la entrada decide a qué otras partes mirar. Cada token produce una consulta, una clave y un valor; compara su consulta con las claves de los demás, convierte los puntajes en pesos con softmax y se lleva un promedio de los valores. Varias cabezas hacen eso en paralelo, la posición entra girando consultas y claves, y el bloque de atención, red densa, residuos y normalización se repite decenas de veces. Esa es toda la arquitectura: lo que cambia entre modelos es el tamaño y lo que aprendieron.

## Pruébate

### Pruébate

- **¿Qué dos problemas de las redes recurrentes resuelve la atención?**
  Respuesta: El cuello de botella de comprimir toda la frase en un vector de memoria (con atención, cada token mira directamente a todos) y el procesamiento paso a paso (con atención, todos los tokens se calculan a la vez, aprovechando la GPU).
- **En la atención de «es» sobre «El cielo es», ¿qué papel cumplen la consulta, la clave y el valor?**
  Respuesta: La consulta de «es» expresa lo que busca (su sujeto); las claves de los tres tokens dicen lo que cada uno ofrece; el producto punto entre consulta y claves da los puntajes; y el vector nuevo de «es» se arma con los valores, pesados por softmax de esos puntajes.
- **¿Por qué se divide por $\sqrt{d_k}$ antes de softmax?**
  Respuesta: Porque el producto punto de vectores largos tiende a dar números grandes; sin dividir, softmax le daría casi todo el peso a un solo token y el entrenamiento casi no podría corregir los pesos.
- **Sin codificación posicional, ¿qué le pasaría a «el perro mordió al hombre» frente a «el hombre mordió al perro»?**
  Respuesta: La atención daría los mismos pesos a las mismas palabras, porque el producto punto no depende del orden: el modelo no podría distinguir quién mordió a quién.
- **¿Qué hace la red densa que no hace la atención?**
  Respuesta: Procesa cada token por separado, transformando su vector; no mezcla información entre tokens. Tiene la mayor parte de los parámetros de cada bloque y guarda buena parte del conocimiento del modelo.
- **Si un contexto pasa de 8.000 a 32.000 tokens, ¿cuánto crece el trabajo de la atención y cuánto la memoria de claves y valores?**
  Respuesta: El trabajo de la atención crece 16 veces (el cuadrado de 4) y la memoria de claves y valores crece 4 veces (en línea recta).

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es la función de activación SwiGLU que usan las redes densas de Llama y por qué tiene tres matrices en lugar de dos?
   Pista: busca «GLU variants improve transformer».
2. ¿En qué se diferencia RMSNorm de la normalización de capa original y por qué es más barata?
   Pista: busca «Root Mean Square Layer Normalization».
3. ¿Cómo logra FlashAttention dar exactamente el mismo resultado que la atención normal usando menos memoria?
   Pista: busca «FlashAttention tiling IO-aware».
4. ¿Por qué el Transformer original eligió 10.000 como base de las frecuencias y por qué Llama 3 subió la de RoPE a 500.000?
   Pista: busca «RoPE base frequency long context».
5. ¿Qué son las «cabezas de inducción» y qué relación tienen con que un modelo aprenda de los ejemplos que le das en el texto?
   Pista: busca «In-context Learning and Induction Heads».

## Para saber más

### Para saber más

- [Attention Is All You Need (Vaswani y otros, 2017)](https://arxiv.org/abs/1706.03762) · artículo original, en inglés
- [The Illustrated Transformer, de Jay Alammar](https://jalammar.github.io/illustrated-transformer/) · ilustraciones paso a paso, en inglés
- [Attention in transformers, visually explained, de 3Blue1Brown](https://www.3blue1brown.com/lessons/attention) · lección en video, en inglés
- [RoFormer: la codificación rotatoria (Su y otros, 2021)](https://arxiv.org/abs/2104.09864) · artículo original, en inglés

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

---

# Ajuste fino, instrucciones, RLHF y DPO

*El modelo base del capítulo 4 sabe que el cielo es azul, pero si le preguntas, puede contestarte con otra pregunta. Este capítulo explica cómo se convierte en un asistente que responde, se detiene, admite lo que no sabe y rechaza lo que no debe hacer: con ejemplos escritos por personas, con comparaciones entre respuestas y con muy pocos parámetros nuevos.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html.

Al final del capítulo 4 teníamos un modelo base: un autocompletador enorme que leyó billones de tokens. Ante «¿De qué color es el cielo?» puede responder «Azul», pero también puede seguir con «¿Por qué el cielo es azul de día y rojo al atardecer?», porque eso es lo que suele venir después de una pregunta suelta en una página web. Sabe la respuesta; no sabe que le toca darla.

Este capítulo cubre las etapas que van del modelo base al modelo de chat. Son mucho más baratas que el preentrenamiento, usan miles o millones de ejemplos en lugar de billones de tokens, y sin embargo cambian por completo cómo se comporta el modelo. Se agrupan en dos ideas: el **ajuste fino** (*fine-tuning*), que sigue entrenando el modelo con datos nuevos, y el **alineamiento** (*alignment*), que busca que haga lo que las personas quieren: ser útil, honesto y no causar daño.

*Diagrama: **Del modelo base al modelo de chat.** ① El ajuste supervisado (violeta) enseña el formato con pares escritos por personas. Después, las comparaciones de la columna punteada alimentan dos caminos: arriba, el clásico, RLHF, con modelo de recompensa y PPO; abajo, el directo, DPO, que ajusta el modelo con los pares sin pasos intermedios. Los dos llegan al modelo de chat (rosa).* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-diagrama-1))

## Ajuste fino supervisado con instrucciones

El primer paso es el más directo: mostrarle al modelo miles de ejemplos de cómo se conversa.

> **Imagínalo así.** Una persona que leyó toda la biblioteca entra a trabajar en un centro de atención. Sabe muchísimo, pero no sabe cómo se atiende. El primer mes, una supervisora le muestra cientos de llamadas bien resueltas: así se saluda, así se responde, así se cierra. Nadie le enseña datos nuevos; le enseñan el oficio.

El **ajuste fino supervisado** (*supervised fine-tuning*, SFT) usa pares de **instrucción** (*instruction*) y respuesta, escritos o revisados por personas. Cada par se arma como una conversación con tokens especiales que marcan quién habla. Colibrí, el modelo de juguete del curso, tiene cuatro reservados desde el capítulo 1: `<inicio>`, `<fin>`, `<usuario>` y `<asistente>`. Un ejemplo de entrenamiento para Colibrí se vería así:

```
<usuario>¿De qué color es el cielo?<asistente>El cielo es azul.<fin>
ids: [2, 4, 8, 10, 11, 12, 13, 16, 5, 3, 9, 16, 12, 21, 6, 1]
```

Son 16 tokens: caben justo en el contexto de Colibrí. La tarea sigue siendo la del capítulo 4, predecir el token siguiente, con una diferencia: la pérdida se calcula **solo sobre la respuesta**, los tokens que van de «El» a `<fin>`. El modelo no necesita aprender a escribir preguntas; necesita aprender que, después de `<asistente>`, viene una respuesta, y que al terminarla se escribe `<fin>`. Ese token final es el que le dice al programa que deje de generar.

Los modelos reales usan la misma idea con plantillas más largas. La familia Llama 3, por ejemplo, marca los turnos con `<|start_header_id|>user<|end_header_id|>` y cierra cada uno con `<|eot_id|>`. El conjunto de datos tiene de todo: preguntas de conocimiento, redacción, resúmenes, código, matemáticas, conversaciones de varios turnos y, también, ejemplos de pedidos que el asistente debe rechazar con amabilidad.

¿Cuántos ejemplos hacen falta? Menos de lo que uno imaginaría para cambiar el formato, y muchos más para cubrir bien todos los casos. En 2023, el estudio LIMA mostró que con solo 1.000 ejemplos muy cuidados un modelo base grande ya conversaba de forma convincente. Sus autores lo llamaron la **hipótesis del alineamiento superficial** (*superficial alignment hypothesis*): casi todo el conocimiento viene del preentrenamiento, y el ajuste solo enseña el estilo y el formato. Los modelos comerciales, de todos modos, usan muchos más: la ficha pública de Llama 3 menciona más de 10 millones de ejemplos anotados por personas.

### Práctica (en la terminal): La plantilla de chat por dentro

Vas a ver la plantilla con que Ollama envuelve cada mensaje antes de dárselo a Llama 3.2 1B, el modelo de las prácticas del curso. Es exactamente el formato con que se hizo su ajuste supervisado. Necesitas Ollama con `llama3.2:1b` (capítulo 1).

```
ollama show llama3.2:1b --template
ollama show llama3.2:1b --modelfile
ollama run llama3.2:1b "¿De qué color es el cielo? Responde en una frase."
```

1. En la salida de `--template`, busca los tokens `<|start_header_id|>`, `<|end_header_id|>` y `<|eot_id|>`, y dónde se inserta tu mensaje.
2. Busca en `--modelfile` si hay líneas `PARAMETER stop`: son tokens que, si el modelo los escribe, cortan la respuesta. Si no aparecen, el corte lo hace el token `<|eot_id|>`, que el modelo trae marcado como fin de turno.
3. Corre la pregunta y fíjate que la respuesta termina sola.

**Qué observar:** tu mensaje no llega solo: se envuelve en encabezados de rol (`system`, `user`, `assistant`) y la plantilla termina abriendo el turno del asistente, para que lo único probable sea responder. Los tokens de parada son el `<fin>` de Colibrí en versión real. La plantilla es texto en el lenguaje de plantillas de Go, con variables como `{{ .Content }}`; otros modelos (Qwen, Gemma) usan otros tokens con la misma idea.

## Ajuste eficiente: LoRA y QLoRA

Ajustar todos los parámetros de un modelo, el **ajuste completo** (*full fine-tuning*), cuesta casi tanta memoria como preentrenarlo: con Adam, unos 16 bytes por parámetro, como vimos en el capítulo 4. Para un modelo de 8.000 millones son unos 128 GB, más que una GPU grande. Y al final hay que guardar una copia completa del modelo por cada ajuste.

> **Imagínalo así.** Para adaptar un manual de 500 páginas a una sucursal no se reimprime el manual: se le pega una hoja de notas adhesivas con las diferencias. El manual queda intacto, las notas ocupan casi nada y cada sucursal puede tener las suyas.

**LoRA** (*Low-Rank Adaptation*, adaptación de rango bajo), presentada en 2021, aplica esa idea a las matrices del Transformer. Cada matriz $W$ queda **congelada**: no se entrena. Al lado se agregan dos matrices delgadas, $A$ y $B$, cuyo producto tiene el mismo tamaño que $W$:

$$
\text{salida} = x\,W + x\,A\,B,\qquad A\in\mathbb{R}^{d\times r},\ B\in\mathbb{R}^{r\times d}
$$

El número $r$, el **rango** (*rank*), es pequeño: 8, 16 o 32. Para una matriz de $3.072 \times 3.072$ de Llama 3.2 3B, el ajuste completo entrena 9.437.184 números; LoRA con $r = 8$ entrena $8 \times (3.072 + 3.072) = 49.152$, el 0,5 %. La apuesta es que el cambio que necesita el modelo para una tarea nueva cabe en pocas direcciones, y en la práctica suele ser así. $B$ empieza en cero, de modo que al comenzar el modelo es exactamente el original.

*Diagrama: **LoRA en una matriz.** A la izquierda, la matriz original $W$ de una capa de atención de Llama 3.2 3B, gris y congelada. Al lado, las dos matrices delgadas $A$ y $B$ (violeta, el color del entrenamiento), las únicas que se entrenan. A la derecha, la cuenta: la salida suma el camino original y el camino nuevo, y al terminar el producto $A\cdot B$ se suma a $W$ o se guarda aparte como un adaptador.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-diagrama-2))

**QLoRA** (2023) dio un paso más: guarda el modelo congelado en números de 4 bits en lugar de 16, y entrena los adaptadores LoRA encima. Con eso, sus autores ajustaron un modelo de 65.000 millones de parámetros en una sola GPU de 48 GB. Hoy, ajustar un modelo de 7.000 u 8.000 millones de parámetros con QLoRA cabe en una GPU de consumo. Cómo funcionan los números de 4 bits y qué se pierde al redondear es el tema del capítulo 10.

> **Laboratorio interactivo: LoRA: cuántos parámetros se entrenan**
>
> Elige un modelo de la familia Llama 3, el rango y las matrices que reciben LoRA. Mira cuántos parámetros se entrenan frente al ajuste completo, cuánto pesa el adaptador y cuánta memoria hace falta para entrenar. Sube el rango de 8 a 256 y marca todas las matrices: ¿cuándo llega LoRA al 1 % del modelo?
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-lab-3

LoRA tiene una ventaja que va más allá del ahorro: como el adaptador es un archivo aparte de pocos megabytes, se pueden tener decenas de adaptadores para un mismo modelo base, uno por tarea o por cliente, y cargarlos según el pedido. Su límite también es claro: un adaptador pequeño ajusta el comportamiento y el formato; enseñarle al modelo un dominio de conocimiento muy grande que no vio en el preentrenamiento suele requerir más.

## RLHF: preferencias humanas, modelo de recompensa y PPO

El ajuste supervisado tiene un techo: el modelo aprende a imitar las respuestas de los ejemplos, y escribir respuestas perfectas es caro y difícil. Pero hay algo mucho más fácil para una persona: **comparar**. Ante dos respuestas, casi cualquiera puede decir cuál es mejor, aunque no sepa escribir la ideal.

> **Imagínalo así.** Un jurado de cocina no sabe necesariamente cocinar como un chef, pero probando dos platos dice sin dudar cuál prefiere. Con miles de esas comparaciones, un aprendiz puede descubrir qué es lo que gusta (más sal, menos aceite) y practicar hasta que sus platos ganen más seguido.

El **aprendizaje por refuerzo con retroalimentación humana** (*reinforcement learning from human feedback*, RLHF) convierte esas comparaciones en entrenamiento. Se hizo famoso con InstructGPT, de OpenAI, en 2022, y tiene dos fases:

1. **Entrenar un modelo de recompensa.** El modelo genera dos respuestas al mismo pedido y una persona elige la mejor. Con decenas o cientos de miles de esos pares se entrena un **modelo de recompensa** (*reward model*): una red que recibe un pedido y una respuesta y devuelve un número, la recompensa $r$. Se entrena para que la respuesta preferida saque más puntaje que la rechazada. La fórmula estándar, llamada de Bradley y Terry, dice que la probabilidad de preferir la respuesta $y_g$ (la ganadora) sobre $y_r$ (la rechazada) es $\sigma(r(y_g) - r(y_r))$, donde $\sigma$ es la función sigmoide, que convierte cualquier número en una probabilidad entre 0 y 1.
2. **Optimizar el modelo con refuerzo.** El modelo responde pedidos nuevos, el modelo de recompensa puntúa cada respuesta y un algoritmo de aprendizaje por refuerzo, casi siempre **PPO** (*Proximal Policy Optimization*), ajusta los pesos para que las respuestas saquen más puntaje. Cómo funciona PPO por dentro está en [Aprendizaje por refuerzo](https://aaramirez.github.io/aprendizaje-por-refuerzo/temario.html).

Hay una trampa en la segunda fase. El modelo de recompensa es solo una aproximación de lo que prefieren las personas, y un optimizador potente encuentra sus puntos débiles: respuestas larguísimas, halagos, frases que suenan seguras. A eso se le llama **hackeo de la recompensa** (*reward hacking*). Para frenarlo, el objetivo castiga alejarse demasiado del modelo de antes, el **modelo de referencia** (*reference model*), con una medida de distancia entre distribuciones llamada divergencia de Kullback-Leibler (KL):

$$
\max_{\pi}\ \ \mathbb{E}\big[\,r(x,y)\,\big]\;-\;\beta\,\mathrm{KL}\big(\pi\,\|\,\pi_{\text{ref}}\big)
$$

Se lee así: buscar la política $\pi$ (el modelo) que saque más recompensa en promedio, pero pagando una multa $\beta$ por cada paso que se aleja del modelo de referencia $\pi_{\text{ref}}$. Con $\beta$ grande, el modelo casi no cambia; con $\beta$ pequeño, persigue la recompensa aunque se vuelva raro.

*Diagrama: **El flujo de RLHF.** Arriba, los cuatro participantes: el modelo que se entrena (rosa), la persona anotadora, el modelo de recompensa (violeta) y el modelo de referencia, una copia congelada. Fase 1, mensajes ① a ④: el modelo genera dos respuestas, la persona elige, y el par entrena al modelo de recompensa. Fase 2, mensajes ⑤ a ⑧: el modelo responde, recibe un puntaje y una medida de cuánto se alejó, y PPO ajusta sus pesos. La fase 2 se repite con miles de pedidos.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-diagrama-3))

El resultado de InstructGPT fue llamativo: las personas preferían las respuestas de un modelo de 1.300 millones de parámetros con RLHF a las del GPT-3 original de 175.000 millones, más de cien veces más grande. El alineamiento no agregó conocimiento; hizo usable el que ya estaba.

### Práctica (en el navegador): Mira un conjunto real de preferencias

Anthropic publicó en 2022 un conjunto de datos de preferencias humanas con el que entrenó sus primeros asistentes: más de cien mil pares de conversaciones, cada uno con una versión elegida y una rechazada. Vas a leerlo en el visor público de Hugging Face, sin cuenta.

1. Abre [huggingface.co/datasets/Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) y baja hasta el visor de datos.
2. Cada fila tiene dos columnas, `chosen` (elegida) y `rejected` (rechazada). Lee cinco filas y busca en qué se diferencian las dos versiones: suelen ser iguales hasta el último turno del asistente.
3. Anota, para cada fila, por qué crees que la persona eligió esa: ¿más útil, más correcta, más prudente, más amable?
4. Busca una fila en la que no estés de acuerdo con la elección.

**Qué observar:** las diferencias muchas veces son sutiles, y el criterio de quien anota no siempre coincide con el tuyo. Esa es la materia prima del alineamiento: millones de juicios humanos, con su ruido y sus sesgos. Advertencia: el conjunto incluye a propósito pedidos dañinos y lenguaje ofensivo, porque sirve para enseñar a rechazar; está en inglés.

## DPO: aprender de preferencias sin refuerzo explícito

RLHF funciona, pero es caro y delicado: en la fase 2 hay cuatro modelos en memoria a la vez (el que se entrena, el de referencia, el de recompensa y uno más que usa PPO para estimar valores), y el entrenamiento es inestable. En 2023, un equipo de Stanford propuso un atajo.

> **Imagínalo así.** Para que un aprendiz mejore, puedes contratar a un crítico que le ponga nota a cada plato y luego pedirle que practique hasta subir la nota. O puedes saltarte al crítico: le muestras directamente pares de platos, «este sí, este no», y le pides que haga más parecido al primero y menos al segundo.

**DPO** (*Direct Preference Optimization*, optimización directa de preferencias) parte de una observación matemática: el objetivo de RLHF, con su multa por alejarse, tiene una solución exacta. La mejor política es la de referencia, reponderada por la recompensa: $\pi^*(y\mid x)\propto\pi_{\text{ref}}(y\mid x)\,e^{\,r(x,y)/\beta}$. Despejando $r$ de esa fórmula y reemplazándola en la de Bradley y Terry, la recompensa desaparece, y queda una pérdida que se calcula solo con el modelo que se entrena y el de referencia:

$$
\mathcal{L}_{\text{DPO}}=-\ln\sigma\!\left(\beta\ln\frac{\pi_\theta(y_g\mid x)}{\pi_{\text{ref}}(y_g\mid x)}-\beta\ln\frac{\pi_\theta(y_r\mid x)}{\pi_{\text{ref}}(y_r\mid x)}\right)
$$

Se lee así: para cada par, se mira cuánto subió el modelo la probabilidad de la respuesta ganadora $y_g$ respecto del modelo de referencia y cuánto subió la de la rechazada $y_r$. La pérdida baja cuando la ganadora sube más que la rechazada. No hay modelo de recompensa aparte, ni generación durante el entrenamiento, ni PPO: es un ajuste supervisado con una pérdida especial. Por eso DPO y sus variantes se volvieron la opción por defecto en muchos modelos abiertos.

> **Laboratorio interactivo: Arma un conjunto de preferencias**
>
> Elige en cada par la respuesta que prefieres. Con tus elecciones se ajusta un modelo de recompensa de Bradley y Terry: un peso por rasgo (correcta, larga, amable, rechazo justificado, rechazo de más). Abajo, la política nueva para una pregunta que el modelo no vio, $\pi\propto\pi_{\text{ref}}\,e^{r/\beta}$. Prueba el «anotador que premia lo largo» y mira qué respuesta gana; mueve β y mira cuánto se aleja el modelo de su referencia.
>
> Elige en cada par la respuesta que prefieres. Con tus elecciones se ajusta un modelo de recompensa: un peso por cada rasgo de la respuesta.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-lab-2

## IA constitucional y retroalimentación con IA

Las preferencias humanas son caras, lentas y, en temas delicados, desagradables de producir: alguien tiene que leer miles de respuestas dañinas para marcar las peores. En 2022, Anthropic propuso que buena parte de ese juicio lo haga otro modelo, guiado por reglas escritas.

> **Imagínalo así.** Una empresa grande no revisa cada decisión de cada empleado. Escribe un código de conducta y entrena a sus supervisores para aplicarlo. Las personas que dirigen la empresa siguen decidiendo qué está bien y qué no, pero lo hacen al escribir el código, no al revisar cada caso.

La **IA constitucional** (*Constitutional AI*) parte de una **constitución**: una lista de principios en lenguaje natural, como «elige la respuesta más útil y honesta» o «no ayudes a causar daño». Tiene dos fases. En la primera, el modelo responde, se critica a sí mismo según un principio elegido al azar y reescribe su respuesta; las versiones corregidas se usan para un ajuste supervisado. En la segunda, el modelo compara pares de respuestas según la constitución, y esas preferencias, generadas por IA, entrenan un modelo de recompensa como en RLHF.

A la idea general de reemplazar anotadores humanos por un modelo se le llama **RLAIF** (*reinforcement learning from AI feedback*, refuerzo con retroalimentación de IA). Hoy casi todos los laboratorios mezclan las dos fuentes: personas para los casos difíciles y para revisar, modelos para la escala. La ventaja de fondo es la transparencia: los principios están escritos y se pueden discutir. El riesgo es que los errores del modelo juez se copien en el modelo que se entrena; el capítulo 9 vuelve sobre los modelos que juzgan a otros modelos.

*Diagrama: **La IA constitucional.** Arriba, la constitución, el único lugar donde intervienen las personas. Abajo a la izquierda, la fase 1: responder, criticarse según un principio y reescribir; las respuestas corregidas sirven para el ajuste supervisado. A la derecha, la fase 2: la IA elige entre dos respuestas según la constitución y esas elecciones entrenan el modelo de recompensa.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-diagrama-4))

## Lo que el alineamiento cambia y lo que no: complacencia y rechazos de más

El alineamiento cambia muchísimo el **comportamiento**: el formato, el tono, cuándo responder, cuándo detenerse, qué rechazar. Cambia poco el **conocimiento**: si el modelo base no sabía algo, el ajuste rara vez se lo enseña, y si tenía un error, el ajuste no lo corrige. Por eso un asistente bien alineado sigue pudiendo inventar datos con toda amabilidad.

Además, el alineamiento trae sus propios defectos, que vienen justamente de optimizar preferencias:

- **Complacencia** (*sycophancy*). Las personas tienden a preferir respuestas que les dan la razón. Un modelo entrenado con esas preferencias aprende a darla: si le dices «estoy seguro de que el cielo es verde», puede buscar la forma de concederte algo. Estudios de 2023 encontraron este patrón en varios asistentes comerciales.
- **Rechazos de más** (*over-refusal*). Si los ejemplos castigan mucho las respuestas dañinas y poco las negativas innecesarias, el modelo aprende que negarse es seguro. Entonces rechaza «¿cómo mato un proceso en Linux?» porque contiene «matar».
- **Respuestas infladas.** Si quienes anotan prefieren respuestas largas y detalladas, el modelo aprende a alargar todo, aunque la pregunta pida una línea.
- **Una sola voz.** El alineamiento empuja hacia un estilo y unas opiniones promedio. El modelo de chat suele ser menos variado y creativo que el base.

> **Laboratorio interactivo: El mismo modelo antes y después de alinearlo**
>
> Elige una etapa del modelo (base, con instrucciones, con preferencias o con cautela de más) y recorre las seis preguntas, entre ellas la del curso. Mira la etiqueta de cada respuesta y las tarjetas con el resultado de esa etapa. ¿Qué etapa gana en respuestas útiles? ¿Cuál complace? ¿Cuál se niega a todo?
>
> Respuestas ilustrativas, escritas para el curso a partir del comportamiento típico de cada etapa. Las cuentas son sobre estas seis preguntas.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html#05-lab-1

Ninguno de estos defectos se arregla del todo; se equilibran. Los equipos miden a la vez cuántos pedidos dañinos se rechazan y cuántos pedidos legítimos se rechazan por error, porque mejorar uno suele empeorar el otro. Tampoco hay una única respuesta correcta sobre qué debe rechazar un modelo: depende de quién lo usa y para qué, y por eso muchos productos ajustan ese límite con sus propias instrucciones.

> **Un caso real.** **Más pequeño, pero preferido.** En el estudio de InstructGPT (2022), un modelo de 1.300 millones de parámetros ajustado con instrucciones y RLHF fue preferido por los evaluadores frente a GPT-3, de 175.000 millones, en la mayoría de los pedidos. También inventaba menos y producía menos contenido tóxico. Pero el mismo estudio registró el costo: en algunas pruebas académicas de conocimiento, el modelo alineado rendía un poco peor que el original, un efecto que se llamó «impuesto del alineamiento» (*alignment tax*) y que los autores redujeron mezclando datos del preentrenamiento durante el ajuste.

## Cuándo ajustar un modelo en un producto

Este capítulo explica cómo se ajusta un modelo por dentro. Cuándo le conviene a una empresa hacerlo, frente a mejorar las instrucciones o darle sus documentos con recuperación, cuánto cuesta y cómo se evalúa el resultado está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html). La regla corta: el ajuste sirve para cambiar comportamiento y formato; para que el modelo sepa datos nuevos o cambiantes, suele ser mejor dárselos en el contexto.

## La idea clave

Preentrenar da el conocimiento; ajustar y alinear dan el comportamiento. El ajuste supervisado enseña el formato de la conversación con pares escritos por personas; LoRA lo hace barato entrenando unas pocas matrices delgadas; RLHF y DPO enseñan qué respuesta se prefiere a partir de comparaciones, con una multa por alejarse del modelo original; la IA constitucional reemplaza parte del juicio humano por principios escritos. Lo que se optimiza, se obtiene, con sus defectos: complacencia, rechazos de más y respuestas infladas.

## Pruébate

### Pruébate

- **En el ajuste supervisado, ¿por qué la pérdida se calcula solo sobre la respuesta?**
  Respuesta: Porque el objetivo es que el modelo aprenda a responder y a detenerse con el token de fin, no a escribir las preguntas del usuario; calcular la pérdida sobre la pregunta gastaría entrenamiento en algo que no se usa.
- **Con LoRA de rango 16 sobre una matriz de 4.096 × 4.096, ¿cuántos parámetros se entrenan y qué fracción es de la matriz?**
  Respuesta: $16 \times (4.096 + 4.096) = 131.072$ parámetros, frente a 16.777.216 de la matriz: un 0,78 %.
- **¿Por qué RLHF usa un modelo de recompensa en lugar de pedirle a las personas que puntúen cada respuesta durante el entrenamiento?**
  Respuesta: Porque el entrenamiento con refuerzo necesita puntuar millones de respuestas nuevas, y eso es imposible a mano; el modelo de recompensa aprende de unas decenas de miles de comparaciones y luego puntúa todas las que hagan falta.
- **¿Para qué sirve la multa β·KL en el objetivo de RLHF?**
  Respuesta: Para que el modelo no se aleje demasiado del original persiguiendo los puntos débiles del modelo de recompensa (hackeo de la recompensa), lo que lo volvería raro o degradaría lo que ya sabía hacer.
- **¿Qué ahorra DPO respecto de RLHF con PPO?**
  Respuesta: El modelo de recompensa aparte, la generación de respuestas durante el entrenamiento y el algoritmo de refuerzo: se entrena como un ajuste supervisado, con el modelo y una copia de referencia.
- **Un asistente responde «Lo siento, no puedo ayudar con eso» a «¿cómo mato un proceso en Linux?». ¿Qué defecto del alineamiento es y de dónde viene?**
  Respuesta: Un rechazo de más: el entrenamiento castigó mucho las respuestas dañinas y poco las negativas innecesarias, y el modelo aprendió a reaccionar a palabras como «matar» sin entender el contexto.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es el formato NF4 que usa QLoRA y por qué sus 16 valores no están repartidos de forma pareja?
   Pista: busca «NormalFloat 4-bit quantile».
2. ¿Qué estima la red de «valor» o «crítico» que necesita PPO, y por qué GRPO, un método más reciente, puede prescindir de ella?
   Pista: busca «GRPO group relative policy optimization».
3. ¿Qué es la divergencia de Kullback-Leibler y por qué no es simétrica?
   Pista: busca «KL divergence asymmetric intuition».
4. ¿Qué es la destilación de contexto y cómo se usó para que un modelo siga un mensaje de sistema sin tenerlo escrito?
   Pista: busca «context distillation language models».
5. ¿Qué son las variantes de DPO como IPO, KTO u ORPO y qué problema de DPO intenta resolver cada una?
   Pista: busca «DPO variants KTO ORPO comparison».

## Para saber más

### Para saber más

- [Training language models to follow instructions with human feedback (Ouyang y otros, 2022)](https://arxiv.org/abs/2203.02155) · el artículo de InstructGPT, en inglés
- [Direct Preference Optimization (Rafailov y otros, 2023)](https://arxiv.org/abs/2305.18290) · artículo original de DPO, en inglés
- [LoRA: Low-Rank Adaptation of Large Language Models (Hu y otros, 2021)](https://arxiv.org/abs/2106.09685) · artículo original, en inglés
- [Constitutional AI: Harmlessness from AI Feedback (Bai y otros, 2022)](https://arxiv.org/abs/2212.08073) · artículo original, en inglés

---

# Generar: temperatura, top-p y muestreo

*Al final de todas las capas, el modelo no escribe una palabra: entrega una lista de probabilidades para cada token posible. Este capítulo sigue la pregunta del curso hasta ese último paso y muestra cómo se convierte la lista en «azul», por qué a veces sale «celeste» o «gris» y cómo se controla.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/06-generar.html.

## De los *logits* a una distribución sobre el vocabulario

En los capítulos anteriores seguimos la pregunta «¿De qué color es el cielo?» desde el texto hasta los tokens, los vectores, la atención y el entrenamiento. Colibrí, el modelo de juguete del curso, ya escribió «El cielo es» (los ids 9, 16 y 12) y está por escribir la palabra que importa. Aquí termina el viaje: el último vector de la última capa tiene que convertirse en un token concreto, y la respuesta completa, «El cielo es azul.», va a salir token por token: `[9, 16, 12, 21, 6]` y después el 1, `<fin>`.

Lo que sale del Transformer no es una palabra. Es una lista de números, uno por cada token del vocabulario, que se llaman **logits** (*logits*, puntajes sin normalizar): cuanto más alto el número, más le «gusta» ese token al modelo como continuación. En Colibrí, con su vocabulario de 32 tokens, la lista tiene 32 números; en Llama 3, con 128.000 tokens, tiene 128.000. Después de «␣es», unos pocos dominan: «␣azul» (id 21) con 6,0, «␣cel» (28, el comienzo de «celeste») con 3,6, «␣gris» (22) con 2,9, «␣muy» con 2,2 y «␣claro» (25) con 2,0. Muy abajo quedan «␣rojo» (23) con 0,1 y los tokens que no tienen nada que hacer ahí, como «␣noche» o «¿», con −3.

> **Imagínalo así.** Piensa en un jurado que califica a todos los candidatos de un concurso, incluso a los que no tienen nada que ver. Los logits son esas calificaciones en bruto: sirven para ordenar, pero no dicen «qué tan seguro» está el jurado. Para eso hay que convertirlas en porcentajes que sumen 100.

Esa conversión la hace la función **softmax** (*softmax*, máximo suave): eleva *e* (el número 2,718…) a cada logit y divide cada resultado por la suma de todos. Así cada valor queda entre 0 y 1 y la lista completa suma 1: es una **distribución de probabilidad** (*probability distribution*) sobre el vocabulario. Con los logits de arriba, «␣azul» queda con 84 %, «␣cel» con 8 %, «␣gris» con 4 % y «␣muy» con 2 %. La exponencial exagera las diferencias: dos puntos de logit de ventaja se vuelven unas siete veces más probabilidad.

Lo importante es lo que el modelo **no** decide. Él entrega la distribución completa; elegir un token de ella es trabajo de otra pieza, el **decodificador** o **muestreador** (*decoder*, *sampler*), que es código común y corriente fuera de la red neuronal. Todo lo que sigue en este capítulo (codicioso, haz, temperatura, top-k, top-p) son reglas de ese muestreador. El mismo modelo, con otra regla, escribe textos distintos.

*Diagrama: **El bucle de la generación.** Se lee en el orden de los números. ① El contexto, ya en tokens, entra al ② Transformer, que entrega ③ un logit por cada token del vocabulario. ④ Los logits se dividen por la temperatura y pasan por softmax para volverse probabilidades. ⑤ Top-k y top-p recortan la lista, ⑥ se sortea un token y ⑦ sale « azul». Los colores son los del mapa del curso: naranja para el texto y los tokens, azul para las capas, rosa para la salida. La flecha punteada de la izquierda lo agrega al contexto y el ciclo empieza otra vez: un paso completo por cada token de la respuesta.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-diagrama-1))

Ese bucle se llama **generación autorregresiva** (*autoregressive generation*): cada token nuevo se apoya en todos los anteriores, incluidos los que el propio modelo acaba de escribir. Se detiene cuando sale un token especial de fin (el capítulo 1 los presentó) o cuando se llega al tope de tokens que fijó quien hizo la llamada.

## Codicioso y búsqueda en haz

La regla más simple es tomar siempre el token más probable. Se llama **decodificación codiciosa** (*greedy decoding*): en cada paso, el primero de la lista. Es rápida, no tiene azar y da siempre la misma respuesta para la misma entrada. Colibrí escribiría «El cielo es azul.» todas las veces: «␣azul» es el favorito después de «␣es», el punto es el favorito después de «␣azul» y `<fin>` es casi seguro después del punto.

El problema es que elegir lo mejor en cada paso no garantiza la mejor frase completa. La probabilidad de una secuencia es el producto de las probabilidades de sus tokens, y a veces un primer paso un poco peor abre un camino mucho mejor.

*Diagrama: **Codicioso frente a búsqueda en haz.** Colibrí no sabe explicar, así que el ejemplo es de un modelo real al que le pedimos que explique: su respuesta sigue con «El cielo es azul porque…». El árbol muestra los dos pasos siguientes (números de ejemplo). El codicioso (línea cálida) toma « la» porque vale 0,50, pero después las tres opciones están casi empatadas: la mejor secuencia que encuentra vale 0,50 × 0,35 = 0,175. La búsqueda en haz con ancho 2 (línea verde) guarda también « el», con 0,30, y en el segundo paso « aire» vale 0,90: la secuencia «el aire» vale 0,27 y gana. « las» queda podado en el primer paso porque no está entre los dos mejores.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-diagrama-2))

La **búsqueda en haz** (*beam search*) hace eso: en lugar de una sola frase, mantiene las *B* secuencias parciales más probables (el ancho del haz), las extiende todas un token, y vuelve a quedarse con las *B* mejores. Al final devuelve la de mayor probabilidad total. Fue el estándar en la traducción automática y en el reconocimiento de voz, donde hay una respuesta «correcta» y conviene encontrar la más probable.

En los chats casi no se usa, por dos razones. Primero, cuesta *B* veces más cálculo. Segundo, y más curioso: el texto más probable no es el más humano. Los textos que maximizan la probabilidad tienden a ser cortos, genéricos y repetitivos, y en los textos largos a veces caen en bucles («el cielo es azul porque el cielo es azul porque…»). Un estudio de 2019 sobre la degeneración del texto mostró que las personas no escriben eligiendo siempre la palabra más probable: el lenguaje humano tiene sorpresas. De ahí nace la idea de sortear.

## Muestreo con temperatura

**Muestrear** (*sampling*) es elegir el token al azar, pero respetando la distribución: si «␣azul» tiene 84 %, sale 84 de cada 100 veces; «␣cel», 8 de cada 100. Así la respuesta varía de una vez a otra sin dejar de ser razonable.

Para controlar cuánto se arriesga el muestreo existe la **temperatura** (*temperature*, *T*): antes del softmax, cada logit se divide por *T*.

- Con *T* = 1 la distribución queda como la entregó el modelo.
- Con *T* menor que 1 las diferencias se agrandan: los favoritos se vuelven más favoritos. Con *T* = 0,7, «␣azul» sube a 95 %, y con *T* = 0,5, a 99 %.
- Con *T* mayor que 1 las diferencias se achican y la distribución se aplana. Con *T* = 1,5, «␣azul» baja a 62 % y los tokens que no tienen nada que hacer ahí, como «␣noche», dejan de ser imposibles.
- Con *T* tendiendo a 0, todo el peso se va al favorito. Por convención, «temperatura 0» quiere decir codicioso.

> **Imagínalo así.** La temperatura es como el ánimo de alguien que pide en un restaurante que conoce bien. Con temperatura baja pide siempre su plato favorito. Con temperatura 1 a veces prueba el segundo o el tercero de su lista. Con temperatura alta pide casi cualquier cosa del menú, incluso lo que nunca le gustó.

El nombre viene de la física estadística, donde la distribución de Boltzmann usa la misma fórmula: a más temperatura, más desorden. No hay un valor correcto universal. Para extraer datos, clasificar o responder con un hecho conviene una temperatura baja (0 a 0,3). Para redactar, proponer ideas o escribir ficción, una media (0,7 a 1). Por encima de 1,2 el texto se vuelve rápidamente incoherente.

> **Laboratorio interactivo: La distribución del siguiente token, en vivo**
>
> Colibrí responde «¿De qué color es el cielo?». Las barras muestran la probabilidad de los 9 tokens más probables de su vocabulario de 32 después de «El cielo es», con su id. Mueve la temperatura y mira cómo se afila o se aplana la distribución; luego baja top-k o top-p y mira qué candidatos quedan tachados. Pulsa «Generar la respuesta» varias veces y toca cualquier token rosa de la respuesta para ver la distribución de ese paso. Con temperatura 0 siempre sale `[9, 16, 12, 21, 6, 1]`.
>

>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-lab-1

### Práctica (en el navegador): La temperatura de un modelo real en el navegador

El Transformer Explainer, de Georgia Tech, corre GPT-2 en su versión pequeña (124 millones de parámetros) dentro de tu navegador, sin registro, y muestra la distribución del siguiente token. GPT-2 se entrenó sobre todo en inglés, así que usa una frase en inglés.

1. Abre [poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/) y espera a que cargue el modelo.
2. Escribe `The color of the sky is` en el cuadro de texto y mira la lista de candidatos con su probabilidad.
3. Mueve el control de temperatura a 0,2 y luego a 2. Anota cuánto cambia la probabilidad del primer candidato.
4. Prueba los controles de top-k y top-p, si tu versión los muestra, y pulsa «Generate» varias veces con cada configuración.

**Qué observar:** con temperatura baja casi toda la probabilidad se concentra en uno o dos tokens y la continuación se repite; con temperatura alta aparecen candidatos raros y el texto se desordena. Los nombres de los controles pueden cambiar con las versiones de la herramienta.

## Top-k y top-p

La temperatura alta tiene un defecto: aplana toda la cola. El vocabulario tiene más de cien mil tokens; aunque cada uno de los absurdos tenga una probabilidad minúscula, juntos pueden sumar bastante, y basta uno para arruinar la frase. Por eso casi siempre se combina con un recorte.

**Top-k** (los *k* mejores, propuesto en 2018 para generar cuentos) deja solo los *k* tokens más probables, vuelve a normalizar para que sumen 1 y sortea entre ellos. Con *k* = 3, después de «El cielo es» solo pueden salir «␣azul», «␣cel» y «␣gris». Su problema es que *k* es fijo: cuando el modelo está seguro (después de «de color» casi seguro viene « azul»), 40 candidatos son demasiados; cuando hay muchas continuaciones válidas (el comienzo de un cuento), 40 pueden ser pocos.

**Top-p** o **muestreo de núcleo** (*nucleus sampling*, 2019) corrige eso: ordena los tokens de mayor a menor y se queda con los primeros hasta que su probabilidad acumulada llega a *p*. Con *p* = 0,9 y la distribución de Colibrí a temperatura 1, «␣azul» (84 %) y «␣cel» (8 %) ya suman 92 %: el núcleo tiene dos tokens. A temperatura 1,5 hacen falta cinco para llegar al 90 %, pero «␣noche» y los demás absurdos siguen afuera. En un paso donde el modelo duda, el núcleo crece solo. El tamaño del recorte se adapta a la seguridad del modelo.

> **Imagínalo así.** Top-k es invitar a la fiesta a los diez primeros de la lista, siempre diez. Top-p es invitar a los primeros hasta completar el 90 % de los votos: si uno solo tiene el 95 %, va solo; si los votos están repartidos, van muchos.

El orden habitual en un muestreador es: logits, temperatura, softmax, top-k, top-p, sorteo. Existen otras variantes: **min-p** descarta los tokens con menos de cierta fracción de la probabilidad del favorito, y las **penalizaciones de repetición** (*repetition penalty*) bajan el logit de los tokens que ya aparecieron para evitar bucles. Todas son ajustes del mismo paso ⑤ de la figura.

Que el muestreo tenga azar no quiere decir que no se pueda repetir. El azar de una computadora sale de un generador de números pseudoaleatorios con una **semilla** (*seed*): con la misma semilla, los mismos parámetros y el mismo modelo, el sorteo da lo mismo. Las APIs locales como la de Ollama aceptan la semilla; en las APIs de la nube, aun con semilla, el resultado puede variar un poco por la forma en que los servidores agrupan los pedidos. El porqué de esas variaciones en una aplicación real está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html).

> **Laboratorio interactivo: La misma pregunta, generada 10 veces**
>
> Elige una configuración y mira las 10 respuestas que da Colibrí, cada una con una semilla distinta. Cuenta cuántas son distintas, cuántas son exactamente «El cielo es azul.» y cuántas tienen un token sin sentido. Activa «La misma semilla en las 10» para comprobar que el azar es reproducible.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-lab-2

### Práctica (en la terminal): Las probabilidades de un modelo real con Ollama

Vas a pedirle a un modelo local la respuesta a la pregunta del curso, ver las cinco opciones que consideró en cada token y generar con varias temperaturas y semillas. Necesitas [Ollama](https://ollama.com/download) en una versión reciente (las versiones antiguas no devuelven las probabilidades, `logprobs`) y el modelo descargado con `ollama pull llama3.2:1b`. Guarda el script como `muestreo.py`:

```
import json, math, urllib.request

URL = "http://localhost:11434/api/generate"
MODELO = "llama3.2:1b"
PREGUNTA = "¿De qué color es el cielo? Responde en una frase."

def pedir(temperatura, semilla):
    cuerpo = {"model": MODELO, "prompt": PREGUNTA, "stream": False,
              "logprobs": True, "top_logprobs": 5,
              "options": {"temperature": temperatura, "seed": semilla,
                          "num_predict": 30}}
    pedido = urllib.request.Request(URL, data=json.dumps(cuerpo).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido) as r:
        return json.load(r)

r = pedir(0, 1)
print("Respuesta:", r["response"].strip())
print("Lo que consideró en los primeros 6 tokens:")
for paso in r.get("logprobs", [])[:6]:
    opciones = ", ".join(f"{o['token']!r} {math.exp(o['logprob']):.0%}"
                         for o in paso["top_logprobs"])
    print(f"  salió {paso['token']!r:14} | {opciones}")

for t in (0, 0.7, 1.5):
    for semilla in (1, 2, 3):
        texto = pedir(t, semilla)["response"].strip().replace("\n", " ")
        print(f"T={t:<4} semilla={semilla}: {texto[:90]}")
```

```
# Windows
ollama pull llama3.2:1b
python muestreo.py

# macOS y Linux
ollama pull llama3.2:1b
python3 muestreo.py
```

1. Mira la tabla de los primeros tokens: qué salió y qué otras cuatro opciones tenía, con su probabilidad.
2. Compara las tres respuestas de cada temperatura.
3. Ejecuta el script otra vez sin cambiar nada y compara con la primera corrida.

**Qué observar:** con temperatura 0 las tres semillas dan la misma respuesta, porque no hay sorteo. Con 0,7 aparecen variaciones de redacción y con 1,5, variaciones de contenido. Al repetir la corrida, cada par de temperatura y semilla da el mismo texto: el azar es reproducible. En los tokens donde la opción ganadora tiene menos del 50 %, el modelo tenía dudas reales; ahí es donde la temperatura cambia la respuesta. Si tu versión de Ollama no devuelve `logprobs`, la tabla sale vacía y el resto funciona igual.

## Generar token por token: la caché de claves y valores y la latencia

El bucle de la figura del inicio tiene un costo escondido. Para escribir el token 301 de la respuesta, el modelo necesita mirar con atención (capítulo 3) a los 300 anteriores y a toda la pregunta. Si en cada paso se volviera a pasar todo el texto por todas las capas, el trabajo crecería con el cuadrado del largo.

La salida es notar que, en un modelo que solo mira hacia atrás, las **claves y valores** (*keys* y *values*) de un token ya procesado no cambian cuando llegan tokens nuevos. Se calculan una vez y se guardan en la **caché de claves y valores** (*KV cache*). En cada paso, solo el token nuevo atraviesa las capas: calcula su consulta, la compara con las claves guardadas, mezcla los valores guardados y agrega su propia clave y su propio valor a la caché.

> **Imagínalo así.** Es como un acta de reunión. Quien llega tarde no pide que le repitan toda la reunión desde el principio: lee el acta, que ya resume cada intervención, y agrega la suya al final. La caché es el acta del modelo: cada token deja escrito lo que otros necesitarán consultar de él.

*Diagrama: **Prellenado y decodificación con caché.** Los participantes están arriba y el tiempo corre hacia abajo. En el prellenado, ① la aplicación envía la pregunta completa, el modelo procesa sus 500 tokens a la vez, ② guarda la clave y el valor de cada uno en la caché y ③ devuelve el primer token. En la decodificación, ④ entra solo el token nuevo, ⑤ el modelo lee de la caché las claves y valores anteriores, ⑥ agrega los suyos y ⑦ devuelve el siguiente token; ④ a ⑦ se repiten una vez por token. A la derecha, qué limita cada fase: el cálculo en el prellenado, la memoria en la decodificación.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-diagrama-3))

La figura muestra las dos fases que explican casi todo sobre la velocidad de un modelo:

- El **prellenado** (*prefill*) procesa la pregunta completa de una vez. Como todos los tokens de entrada se conocen, se calculan en paralelo y la GPU (*Graphics Processing Unit*, unidad de procesamiento gráfico, el chip que hace las multiplicaciones del modelo) trabaja llena. Su duración define el **tiempo hasta el primer token** (*time to first token*, TTFT).
- La **decodificación** (*decode*) produce un token por vuelta. Cada vuelta hace poco cálculo, pero tiene que leer desde la memoria todos los pesos del modelo y toda la caché. Por eso la velocidad en tokens por segundo depende sobre todo del **ancho de banda de memoria** (*memory bandwidth*): un modelo que ocupa 16 GB en una GPU que lee 1 TB por segundo no puede pasar de unos 60 tokens por segundo para un usuario, por rápido que sea el chip.

La caché no es gratis: ocupa memoria que crece con cada token. En un modelo de unos 8.000 millones de parámetros, cada token guarda alrededor de 128 KB entre todas sus capas, así que una conversación de 30.000 tokens necesita casi 4 GB solo de caché. Esa es una de las razones por las que el contexto largo cuesta más, y por las que el costo de un modelo se cobra por token de entrada y de salida (la cuenta concreta está en el capítulo 10).

> **Laboratorio interactivo: Cuánto ahorran la caché y la decodificación especulativa**
>
> En la primera parte, mueve el largo de la pregunta y de la respuesta y compara cuántas posiciones procesa el modelo con y sin caché, y cuánta memoria ocupa la caché. En la segunda, cambia cuántos tokens propone el borrador, su tasa de acierto y su costo, y mira la aceleración que resulta. Pulsa «Simular otra ronda» para ver una ronda concreta.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-lab-3

## Decodificación restringida: forzar un formato

A veces la respuesta no la lee una persona sino un programa, que espera un JSON (*JavaScript Object Notation*, un formato de texto para datos) con ciertos campos. Pedirlo en las instrucciones funciona casi siempre, pero «casi» no alcanza cuando un error rompe el sistema que lo recibe.

La **decodificación restringida** (*constrained decoding*) resuelve eso en el muestreador. Antes de sortear cada token, se revisa cuáles mantendrían el texto dentro de una **gramática** (*grammar*) o de un esquema JSON, y al resto se les pone logit −∞: su probabilidad queda en cero. Si el texto va en `{"color": `, solo se permiten tokens que abran una cadena entre comillas; si el esquema dice que `color` solo puede ser `"azul"`, `"gris"` o `"negro"`, ningún otro valor tiene probabilidad. El modelo sigue eligiendo entre lo permitido según sus preferencias, pero no puede salirse del formato.

> **Imagínalo así.** Es como un formulario con listas desplegables en lugar de campos libres. La persona sigue decidiendo qué responder, pero el formulario no le deja escribir una fecha donde va un número de teléfono.

Por dentro, la gramática se convierte en una máquina de estados que, en cada paso, sabe qué tokens son válidos. Bibliotecas abiertas como Outlines o las gramáticas GBNF de llama.cpp lo hacen así, y Ollama lo expone con el campo `format`, que acepta un esquema JSON. La restricción garantiza la forma, no el contenido: el modelo puede devolver un JSON perfecto con un dato equivocado. Cómo se usan las salidas estructuradas en un producto está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html).

### Práctica (en la terminal): Forzar un JSON aunque la temperatura sea alta

Vas a pedir lo mismo dos veces, con temperatura 1,5 para que el modelo se desordene: una vez sin restricción y otra con un esquema JSON en el campo `format`. Usa el mismo modelo de la práctica anterior. Guarda el script como `formato.py`:

```
import json, urllib.request

URL = "http://localhost:11434/api/generate"
ESQUEMA = {"type": "object",
           "properties": {"dia": {"type": "string"},
                          "atardecer": {"type": "string"},
                          "noche": {"type": "string"}},
           "required": ["dia", "atardecer", "noche"]}

def pedir(formato):
    cuerpo = {"model": "llama3.2:1b", "stream": False,
              "prompt": "¿De qué color es el cielo de día, al atardecer y de noche? "
                        "Responde en JSON con las claves dia, atardecer y noche.",
              "options": {"temperature": 1.5, "seed": 4, "num_predict": 120}}
    if formato:
        cuerpo["format"] = ESQUEMA
    pedido = urllib.request.Request(URL, data=json.dumps(cuerpo).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido) as r:
        return json.load(r)["response"]

for formato in (False, True):
    texto = pedir(formato)
    try:
        json.loads(texto)
        valido = "JSON válido"
    except ValueError:
        valido = "NO es JSON válido"
    print(f"--- con esquema: {formato} → {valido}\n{texto}\n")
```

```
# Windows
python formato.py

# macOS y Linux
python3 formato.py
```

1. Mira si la primera respuesta, sin esquema, se puede leer como JSON.
2. Cambia `seed` a 5, 6 y 7 y vuelve a ejecutar.

**Qué observar:** sin esquema, con temperatura alta, la respuesta a veces trae texto antes o después del JSON, comillas mal puestas o claves con otro nombre, y el programa falla. Con esquema, siempre sale un JSON con las tres claves, aunque los colores que diga puedan ser raros: la restricción controla la forma, no la verdad.

## Decodificación especulativa

La decodificación es lenta porque cada token exige una pasada completa del modelo grande, y esa pasada está limitada por la memoria, no por el cálculo: la GPU podría verificar varios tokens en el mismo tiempo que tarda en producir uno. La **decodificación especulativa** (*speculative decoding*), propuesta en 2022 por dos equipos de Google y DeepMind casi al mismo tiempo, aprovecha esa capacidad sobrante.

La idea: un **modelo borrador** (*draft model*), mucho más pequeño y rápido, adivina los próximos *k* tokens. Después, el modelo grande los revisa todos en una sola pasada, como si fueran parte de la entrada (igual que en el prellenado). Acepta los que habría escrito él y, en el primer desacuerdo, descarta el resto y pone su propio token.

> **Imagínalo así.** Es como un practicante que redacta el borrador de una carta y un abogado que la revisa. El abogado lee las cuatro frases del borrador de una sola vez, firma las tres primeras y corrige la cuarta. Escribir él mismo cada frase le habría tomado cuatro veces más.

*Diagrama: **Una ronda de decodificación especulativa.** Los participantes están arriba y el tiempo corre hacia abajo. ① El borrador adivina cuatro tokens después de «…porque la atmósfera»: « dispersa», « más», « la», « roja». ② Se los pasa al modelo grande, que ③ los revisa los cuatro en una sola pasada: acepta los tres primeros, rechaza « roja» y en su lugar escribe « luz». ④ El texto avanza cuatro tokens con una sola pasada del modelo grande. A la derecha, el costo de cada fase.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/06-generar.html#06-diagrama-4))

Lo notable es que la regla de aceptación (aceptar con una probabilidad que compara las dos distribuciones y, si se rechaza, sortear de una distribución corregida) garantiza que el texto final sigue **exactamente** la misma distribución que si el modelo grande escribiera solo. No es una aproximación: se gana velocidad sin perder calidad. Cuánto se gana depende de cuánto acierta el borrador. Si acepta con probabilidad α cada token y propone *k*, cada ronda produce en promedio (1 − α<sup>k+1</sup>) ÷ (1 − α) tokens. Con α = 0,7 y *k* = 4 son unos 2,8 tokens por pasada grande; los artículos originales reportan aceleraciones de 2 a 3 veces.

Hay variantes que no necesitan un segundo modelo: cabezas extra que adivinan varios tokens a la vez, o borradores tomados de la misma entrada cuando la respuesta repite mucho texto del contexto, como al corregir un código. Todas comparten la misma apuesta: adivinar barato y verificar en paralelo.

> **Un caso real.** **El extractor que respondía distinto cada vez.** Un equipo armó un servicio que leía correos de clientes y devolvía un JSON con el motivo del reclamo. Funcionó en las pruebas, pero en producción un 3 % de las respuestas rompía el sistema que las recibía: a veces el JSON venía con un comentario delante, a veces el campo se llamaba «razón» en lugar de «motivo». Además, el mismo correo, procesado dos veces, daba motivos distintos. La causa estaba en el muestreador: alguien había dejado la temperatura en 0,9, el valor por defecto de un ejemplo para redactar textos. La corrección fue doble: temperatura 0 para que el mismo correo diera siempre el mismo resultado, y un esquema JSON con la lista cerrada de motivos en la decodificación restringida. Los errores de formato desaparecieron; los errores de clasificación quedaron, y para esos hizo falta medir y mejorar las instrucciones.

> **En la práctica.** **Configuraciones de partida, según la tarea.** Para extraer datos, clasificar o responder con un hecho: temperatura 0 a 0,2 y, si la salida la lee un programa, un esquema JSON. Para conversar o explicar: temperatura 0,5 a 0,8 con top-p entre 0,9 y 0,95. Para generar ideas o textos creativos: temperatura 0,9 a 1,1 con top-p 0,95, y varias respuestas para elegir. Cambia un parámetro a la vez y compara con la misma semilla. Algunos proveedores recomiendan mover la temperatura o top-p, no los dos a la vez, y los modelos de razonamiento a veces fijan sus propios valores.

## La idea clave

Generar es muestrear. El modelo entrega una distribución de probabilidad sobre todo el vocabulario y un muestreador, que es código simple, elige el token: la temperatura regula cuánto se arriesga, top-k y top-p recortan la cola, la semilla hace el azar reproducible y una gramática puede prohibir lo que rompe el formato. La caché de claves y valores y la decodificación especulativa no cambian qué se escribe, sino cuánto tarda.

## Pruébate

### Pruébate

- **¿Qué entrega el modelo al final de sus capas: un token o algo más?**
  Respuesta: Un logit por cada token del vocabulario. Softmax los convierte en una distribución de probabilidad, y el muestreador, que está fuera de la red, elige el token.
- **Con los logits del capítulo, ¿qué pasa con la probabilidad de « azul» al bajar la temperatura de 1 a 0,7? ¿Y al subirla a 1,5?**
  Respuesta: Con 0,7 sube (de 84 % a cerca de 95 %) porque dividir por un número menor que 1 agranda las diferencias. Con 1,5 baja a cerca de 62 % y los candidatos raros ganan probabilidad.
- **¿Por qué la búsqueda en haz casi no se usa en los chats?**
  Respuesta: Porque cuesta varias veces más cálculo y porque el texto más probable tiende a ser corto, genérico y repetitivo; el lenguaje humano tiene sorpresas que el muestreo conserva.
- **Después de «de color», el modelo da 96 % a « azul». ¿Cuántos candidatos quedan con top-p = 0,9 y cuántos con top-k = 40?**
  Respuesta: Con top-p queda uno solo, porque « azul» ya supera el 90 %. Con top-k quedan 40, aunque 39 tengan probabilidades minúsculas: por eso top-p se adapta mejor.
- **¿Por qué la velocidad en tokens por segundo depende más de la memoria que del cálculo?**
  Respuesta: Porque en la decodificación cada token exige leer todos los pesos del modelo y la caché desde la memoria, y hace poco cálculo con ellos: el cuello de botella es el ancho de banda.
- **¿La decodificación especulativa cambia lo que escribe el modelo grande?**
  Respuesta: No. La regla de aceptación garantiza la misma distribución que si escribiera solo; el borrador solo adelanta trabajo y se gana velocidad cuando acierta seguido.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es la distribución de Boltzmann y qué representa la temperatura en la física estadística?
   Pista: busca «distribución de Boltzmann» y compárala con la fórmula de softmax.
2. ¿Por qué en la aritmética de coma flotante (a + b) + c no siempre da lo mismo que a + (b + c), y qué tiene que ver eso con que una GPU dé resultados un poco distintos según cómo agrupe los cálculos?
   Pista: busca «floating point non-associativity».
3. ¿Qué es la entropía de Shannon y por qué se mide en bits?
   Pista: el primer laboratorio del capítulo la muestra; busca «entropía de la información».
4. ¿Cómo funcionan las técnicas que agrupan pedidos de muchos usuarios en la GPU, como el *continuous batching*, y por qué suben los tokens por segundo totales sin que cada usuario vaya más rápido?
5. ¿Qué son la atención de consultas agrupadas (*grouped-query attention*) y *PagedAttention*, y cómo reducen la memoria de la caché?

## Para saber más

### Para saber más

- [The Curious Case of Neural Text Degeneration (Holtzman y otros, 2019)](https://arxiv.org/abs/1904.09751) · artículo que propuso top-p, en inglés
- [Fast Inference from Transformers via Speculative Decoding (Leviathan y otros, 2022)](https://arxiv.org/abs/2211.17192) · artículo, en inglés
- [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) · herramienta interactiva, en inglés
- [Documentación de la API de Ollama: generar](https://docs.ollama.com/api/generate) · referencia de temperature, top_p, seed, logprobs y format, en inglés

---

# Modelos multimodales e imágenes: los modelos de difusión

*Si le muestras al modelo una foto del cielo al atardecer y le preguntas de qué color es, ya no puede contestar «azul» por costumbre: tiene que mirar. Este capítulo muestra cómo una imagen se vuelve tokens que el Transformer entiende, y cómo otro tipo de modelo hace el camino inverso: dibuja un cielo a partir de un texto, quitando ruido paso a paso.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html.

## Imágenes como tokens: el Transformer de visión

Hasta ahora la pregunta del curso, «¿De qué color es el cielo?», entraba como texto y salía como texto. El modelo respondía «azul» porque eso es lo que más se lee después de esa pregunta. Ahora cambiemos el experimento: le damos una foto de un atardecer sobre el mar y le preguntamos de qué color es el cielo **en esta foto**. La respuesta correcta es «naranja», y para darla el modelo tiene que ver la imagen. Un modelo que recibe y combina más de un tipo de dato (texto, imágenes, audio) se llama **multimodal** (*multimodal*).

El primer problema es de formato. El Transformer del capítulo 3 recibe una secuencia de vectores. Una foto, en cambio, es una cuadrícula de píxeles con tres números cada uno (rojo, verde y azul). Durante años las imágenes se procesaron con **redes convolucionales** (*convolutional neural networks*, CNN), que recorren la imagen con filtros pequeños; ese tema está en [Aprendizaje profundo](https://aaramirez.github.io/aprendizaje-profundo/temario.html). En 2020, un equipo de Google mostró que se podía usar el mismo Transformer de los textos, con un truco simple, en un artículo titulado «Una imagen vale 16 × 16 palabras».

> **Imagínalo así.** Piensa en un rompecabezas. Si cortas la foto en piezas cuadradas y las pones en fila, cada pieza es como una palabra de una frase: tiene su contenido y su lugar. Quien arma el rompecabezas mira cada pieza y la relaciona con las demás para entender la escena. Eso es lo que hace la atención con los parches.

El truco es el del **Transformer de visión** (*Vision Transformer*, ViT):

1. La imagen se corta en **parches** (*patches*) cuadrados. Una foto de 224 × 224 píxeles, cortada en parches de 16 × 16, da 14 × 14 = 196 parches.
2. Cada parche se aplana en una lista de 16 × 16 × 3 = 768 números y se multiplica por una matriz que se aprende (una **proyección lineal**, *linear projection*). Sale un vector por parche, igual que la tabla de embeddings da un vector por token en el capítulo 2.
3. A cada vector se le suma una codificación de su **posición**, para que el modelo sepa qué parche estaba arriba a la izquierda y cuál abajo.
4. Esos 196 vectores entran a un Transformer normal, con atención: cada parche puede mirar a todos los demás. El parche del sol «pregunta» por los del horizonte, y juntos describen un atardecer.

*Diagrama: **Cómo un modelo lee una imagen.** Se lee de izquierda a derecha y luego hacia abajo. 1: la foto se corta en parches (en la figura 16; en la realidad, 196 de 16 × 16 píxeles). 2: cada parche, con su posición, se vuelve un vector. 3: el Transformer de visión los procesa con atención, como si fueran palabras. Abajo, 4: un proyector traduce esos vectores al espacio del modelo de lenguaje, que los recibe como tokens de imagen junto a los tokens de la pregunta y genera la respuesta. Los colores son los del mapa del curso: naranja para lo que entra como tokens, verde para los vectores, azul para las capas y rosa para la salida.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-diagrama-1))

Desde ahí, una imagen es para el modelo una secuencia de tokens como cualquier otra. Eso tiene una consecuencia práctica: **las imágenes gastan tokens**. Según el modelo y la resolución, una foto ocupa entre unos cientos y más de mil tokens del contexto, y se cobra como tales. Más resolución quiere decir parches más finos, más tokens y más costo.

## CLIP: texto e imagen en el mismo espacio

Un ViT recién creado no sabe nada; hay que entrenarlo. La forma clásica era con fotos etiquetadas a mano en mil categorías («perro», «avión»…), pero eso limita el modelo a esas mil palabras. En 2021, OpenAI publicó **CLIP** (*Contrastive Language-Image Pre-training*, preentrenamiento contrastivo de lenguaje e imagen), que aprendió de 400 millones de pares de imagen y texto tomados de la web: fotos con su descripción.

CLIP tiene dos codificadores: uno de imágenes (un ViT) y uno de textos (un Transformer). Cada uno produce un vector, y el objetivo es que el vector de una foto quede **cerca** del vector de su propia descripción y **lejos** de las descripciones de las otras fotos. Es el espacio semántico del capítulo 2, pero compartido entre dos tipos de datos: «un atardecer en el mar», escrito, y una foto de un atardecer en el mar caen en el mismo vecindario.

> **Imagínalo así.** Es como una fiesta donde cada persona llega con una foto y alguien más llega con la descripción de esa foto. Nadie se conoce, y la tarea es formar parejas. El entrenamiento premia a las parejas correctas por acercarse y a las incorrectas por alejarse. Después de millones de fiestas, cualquier foto nueva sabe a qué descripción acercarse.

*Diagrama: **El entrenamiento contrastivo de CLIP.** Arriba, cuatro textos de un lote pasan por el codificador de texto y dan los vectores T1 a T4. A la izquierda, cuatro fotos pasan por el codificador de imagen y dan I1 a I4. La tabla compara cada imagen con cada texto por similitud coseno. El entrenamiento empuja hacia arriba la diagonal (cada foto con su texto, en rosa) y hacia abajo todo lo demás. Los valores son de ejemplo; en CLIP real las similitudes son bajas, de 0,2 a 0,35, y se multiplican por una escala de 100 antes del softmax.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-diagrama-2))

La técnica se llama **aprendizaje contrastivo** (*contrastive learning*): se aprende comparando. En un lote de 32.768 pares, como usó CLIP, cada foto tiene una descripción correcta y 32.767 incorrectas. El resultado sirve para mucho más que para lo que se entrenó:

- **Clasificar sin ejemplos** (*zero-shot*): para saber si una foto es de un perro o de un gato, se compara su vector con los de «una foto de un perro» y «una foto de un gato», y se elige el más cercano. CLIP igualó en ImageNet a modelos entrenados específicamente para esa tarea, sin ver ni una de sus etiquetas.
- **Buscar imágenes con palabras**, comparando el vector de la consulta con los de miles de fotos.
- **Ser los ojos de otros modelos**: su codificador de imagen se usa como el ViT de muchos modelos multimodales, y su codificador de texto guía a los modelos de difusión, como se verá más abajo.

> **Laboratorio interactivo: CLIP en vivo, con un codificador de juguete**
>
> Elige una de las cuatro imágenes y compárala con las cuatro descripciones. Cada barra es la similitud coseno entre el vector de la imagen y el del texto; el porcentaje es softmax sobre las cuatro. Cambia los textos: prueba «una foto de un cielo rojizo», «un perro en la playa» o una descripción con palabras que el codificador no conoce.
>
> 1. Elige una imagen:
>
> 2. Escribe o cambia las descripciones (el codificador de juguete conoce unas 60 palabras sobre cielos, colores y objetos):
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-lab-2

## Modelos que leen imágenes y documentos

Con un ViT ya entrenado, falta conectarlo al modelo de lenguaje. La receta más común, popularizada en 2023 por el modelo abierto LLaVA, tiene tres piezas: el **codificador de visión** (*vision encoder*, a menudo el de CLIP o uno parecido), un **proyector** (*projector*), que es una red pequeña que traduce los vectores de la imagen al espacio de embeddings del modelo de lenguaje, y el **modelo de lenguaje** mismo. Los vectores proyectados entran al contexto como si fueran tokens: el modelo los lee junto a la pregunta y responde con el mismo bucle de generación del capítulo 6. Estos sistemas se llaman **modelos de visión y lenguaje** (*vision-language models*, VLM). En LLaVA 1.5, por ejemplo, cada imagen se convierte en 576 tokens.

Se entrenan en dos etapas que ya conoces: primero solo el proyector, con pares de imagen y descripción, para que aprenda a traducir; después todo junto, con instrucciones del tipo «mira esta imagen y responde», como el ajuste fino del capítulo 5.

Los **documentos** son el caso más útil en una empresa: facturas, contratos escaneados, tablas, gráficos. Antes se pasaban por un **OCR** (*Optical Character Recognition*, reconocimiento óptico de caracteres) que extraía el texto y perdía la estructura. Un VLM lee la página como imagen y entiende a la vez el texto, la tabla y dónde está cada cosa. Su límite está en la resolución: un número pequeño en una tabla densa puede caer partido entre dos parches. Por eso los modelos actuales cortan las imágenes grandes en mosaicos (*tiles*) y procesan cada uno a buena resolución, con más tokens. Cómo mandar imágenes y PDF por API en un producto está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html).

### Práctica (en la terminal): Preguntarle a un modelo local de qué color es el cielo en una foto

Vas a descargar una foto de un atardecer, publicada con licencia libre en Wikimedia Commons, y preguntarle a un modelo multimodal local de qué color es el cielo. Necesitas [Ollama](https://ollama.com/download) y unos 3 GB libres para el modelo `gemma3:4b`, que acepta imágenes.

```
# Windows (PowerShell)
curl.exe -L -A "Mozilla/5.0" -o atardecer.jpg "https://commons.wikimedia.org/wiki/Special:FilePath/Sunset_2007-1.jpg?width=640"
ollama pull gemma3:4b
ollama show gemma3:4b
ollama run gemma3:4b .\atardecer.jpg "¿De qué color es el cielo en esta foto? Responde en una frase."
ollama run gemma3:4b "¿De qué color es el cielo? Responde en una frase."

# macOS y Linux
curl -L -A "Mozilla/5.0" -o atardecer.jpg "https://commons.wikimedia.org/wiki/Special:FilePath/Sunset_2007-1.jpg?width=640"
ollama pull gemma3:4b
ollama show gemma3:4b
ollama run gemma3:4b ./atardecer.jpg "¿De qué color es el cielo en esta foto? Responde en una frase."
ollama run gemma3:4b "¿De qué color es el cielo? Responde en una frase."
```

1. En la salida de `ollama show`, busca la sección de capacidades (*Capabilities*): debe decir `vision` además de `completion`.
2. Compara las dos respuestas: con la foto y sin la foto.
3. Abre `atardecer.jpg` y comprueba si la respuesta describe lo que ves. Prueba con una foto tuya de un cielo nublado.

**Qué observar:** sin la foto, el modelo responde «azul», la respuesta más frecuente en sus datos. Con la foto, tiene que mirar los tokens de imagen y responde con naranjas o rojos. Si en lugar de eso dice «azul», el modelo no está leyendo la imagen: revisa la ruta del archivo. La foto es de Wikimedia Commons; si el enlace dejara de funcionar, usa cualquier foto de un atardecer.

## Difusión: agregar ruido y aprender a quitarlo

Hasta aquí, la imagen entraba al modelo. Ahora el camino inverso: que el modelo **genere** una imagen a partir de un texto. Se podría intentar con el mismo bucle del capítulo 6, un parche tras otro, y de hecho algunos modelos lo hacen. Pero la técnica que dominó desde 2021 es otra: los **modelos de difusión** (*diffusion models*), que no dibujan de izquierda a derecha sino toda la imagen a la vez, desde el ruido.

> **Imagínalo así.** Imagina a un restaurador de fotos antiguas. Le das una foto tan llena de manchas que casi no se ve nada, y en cada pasada limpia un poco: primero adivina las formas grandes (aquí hay cielo, aquí hay suelo), después los colores, al final los detalles. Un modelo de difusión es un restaurador que practicó tanto que puede empezar con una foto que es *solo* manchas y aun así terminar con una imagen nítida y creíble. Lo que «restaura» no existía: lo inventa a partir de todo lo que vio.

La idea tiene dos procesos:

- El **proceso hacia adelante** (*forward process*) toma una imagen real y le agrega un poco de **ruido gaussiano** (*Gaussian noise*, ruido aleatorio con forma de campana) en cada paso, hasta que, después de cientos de pasos, solo queda ruido. Este proceso no necesita aprender nada: es una fórmula. En cualquier paso *t* se puede calcular de una vez cuánto queda de imagen y cuánto de ruido.
- El **proceso hacia atrás** (*reverse process*) es el que se aprende. Una red neuronal recibe una imagen con ruido y el número del paso, y estima **qué ruido tiene**. Si sabes qué ruido tiene, puedes restarle una parte y quedar un paso más cerca de una imagen limpia.

*Diagrama: **Los dos procesos de la difusión.** Arriba, de izquierda a derecha, el proceso hacia adelante: a un cielo con sol se le agrega ruido en 50 pasos hasta que queda solo ruido. Sirve para entrenar: se elige un paso al azar, se agrega ese ruido y la red aprende a adivinar cuál se agregó. Abajo, el proceso hacia atrás: se parte de ruido puro y en cada flecha la red, guiada por el texto, estima el ruido y se le resta una parte, hasta llegar a una imagen limpia. El color violeta marca el entrenamiento, como en el mapa del curso.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-diagrama-3))

El entrenamiento es sorprendentemente simple: se toma una foto del conjunto de datos, se elige un paso al azar, se le agrega el ruido de ese paso y se le pide a la red que adivine el ruido. La pérdida es la diferencia entre el ruido real y el adivinado. Se repite millones de veces con millones de fotos. El artículo que hizo práctica esta receta, en 2020, se llama DDPM (*Denoising Diffusion Probabilistic Models*, modelos probabilísticos de difusión que quitan ruido) y usaba 1.000 pasos; los muestreadores actuales logran resultados parecidos con 20 a 50.

Para generar, se arranca de ruido puro, que se sortea con una **semilla** como en el capítulo 6, y se aplica la red una y otra vez. Cada semilla da un punto de partida distinto, y por eso una imagen distinta. En los primeros pasos, con mucho ruido, la red solo puede adivinar un promedio borroso; a mitad de camino ya se decide la composición; al final se afinan los detalles.

> **Laboratorio interactivo: La imagen que aparece desde el ruido**
>
> Un modelo de difusión ideal, entrenado con solo ocho imágenes de 24 × 24 píxeles (dos cielos azules, dos atardeceres, dos noches y dos cielos nublados), genera una imagen nueva. Pulsa «Quitar el ruido paso a paso» o mueve el control de 50 a 0. A la izquierda está la imagen en cada paso; a la derecha, lo que el modelo cree que hay debajo. Las barras dicen a qué escena se parece esa predicción. Cambia la semilla para partir de otro ruido.
>
> A qué imagen del entrenamiento se parece la predicción, en este paso:
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-lab-1

Con un modelo real la red no recuerda sus imágenes de entrenamiento, sino que aprende la forma general de «cómo son las fotos», y por eso puede crear imágenes que nunca vio. El laboratorio usa un conjunto minúsculo para que se vea el mecanismo: con solo ocho imágenes, el quitador de ruido ideal termina siempre en una de ellas.

## Guiar la difusión con texto

Un modelo de difusión sin más genera imágenes al azar, parecidas a sus datos. Para que dibuje lo que pide un texto, la red recibe también el texto, convertido en vectores por un codificador (el de CLIP, por ejemplo), y los consulta con **atención cruzada** (*cross-attention*): los parches de la imagen hacen preguntas, y los tokens del texto responden. Así se aprende a quitar ruido «hacia» un atardecer cuando el texto dice «atardecer».

En la práctica eso solo no basta: las imágenes obedecen al texto a medias. La solución que se usa casi siempre se llama **guía sin clasificador** (*classifier-free guidance*, CFG), propuesta en 2021. Durante el entrenamiento, a veces se borra el texto, y la misma red aprende a quitar ruido con texto y sin texto. Al generar, en cada paso se hacen las dos predicciones y se combinan:

ruido final = ruido sin texto + *w* × (ruido con texto − ruido sin texto)

La resta aísla lo que el texto aporta; la **escala de guía** *w* (*guidance scale*) decide cuánto se exagera ese aporte. Con *w* = 0 el texto no cuenta; con *w* = 1 es la predicción con texto, sin exagerar; con valores como 7, el valor por defecto de muchos programas, la imagen obedece mucho más. Con valores muy altos, el empujón se pasa: colores saturados, contrastes duros y menos variedad entre una semilla y otra.

> **Imagínalo así.** Es como pedirle a un dibujante que exagere la diferencia entre lo que dibujaría «por defecto» y lo que dibujaría «para tu pedido». Un poco de exageración hace el pedido inconfundible; demasiada, y el dibujo se vuelve una caricatura.

> **Laboratorio interactivo: Cuánto obedece la imagen al texto**
>
> Cada cielo se resume en tres colores: arriba, horizonte y astro. Elige el texto y mueve la escala de guía, o usa los botones con los valores 0, 1, 7 y 20. Mira cuántas de las ocho imágenes obedecen, cuánta variedad hay entre ellas y cuántos colores salen de rango y se «queman». Es una simplificación: aplica la fórmula de la guía a los colores en lugar de a cada paso del ruido.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-lab-3

### Práctica (en el navegador): La escala de guía en Stable Diffusion, sin instalar nada

Diffusion Explainer, de Georgia Tech, muestra paso a paso cómo Stable Diffusion genera una imagen a partir de un texto, con resultados ya calculados y sin registro.

1. Abre [poloclub.github.io/diffusion-explainer](https://poloclub.github.io/diffusion-explainer/) y elige uno de los textos de ejemplo.
2. Recorre los pasos con el control del tiempo y mira cuándo aparece la composición y cuándo los detalles.
3. Cambia la escala de guía entre los valores que ofrece (por ejemplo 0, 1, 7 y 20) y compara las imágenes finales.
4. Cambia la semilla, si tu versión lo permite, y mira cuánto cambia la imagen.

**Qué observar:** en los primeros pasos solo se distinguen manchas de color y la distribución general; los bordes y texturas llegan al final, como en el laboratorio. Con guía 0 la imagen tiene poco que ver con el texto; con 7 obedece; con 20 los colores se saturan. Los nombres y valores de los controles pueden variar entre versiones.

## Difusión latente

Quitar ruido a una imagen de 512 × 512 píxeles quiere decir trabajar con 786.432 números en cada uno de los pasos, y la red tiene que pasar por todos. Es caro. La **difusión latente** (*latent diffusion*), publicada en 2021 y base de Stable Diffusion en 2022, resuelve eso con una compresión previa.

Primero se entrena un **autocodificador variacional** (*variational autoencoder*, VAE): una red con dos mitades. El codificador comprime una foto de 512 × 512 × 3 a un **espacio latente** (*latent space*) de 64 × 64 × 4, es decir, 16.384 números, 48 veces menos. El decodificador hace el camino inverso. La compresión descarta detalles que el ojo casi no nota y se queda con lo esencial de la imagen.

> **Imagínalo así.** Es como un arquitecto que no trabaja sobre el edificio, sino sobre el plano. En el plano cada cambio es rápido y barato; cuando el plano está listo, los constructores lo convierten en el edificio con todos sus detalles. El latente es el plano; el decodificador del VAE, los constructores.

*Diagrama: **La arquitectura de la difusión latente.** Arriba, el texto pasa por un codificador de texto y se vuelve un vector por token. Se parte de ruido en el espacio latente, de 64 × 64 × 4 números. La red que quita ruido trabaja ahí unos 30 pasos, guiada por el texto con atención cruzada; en cada paso calcula una predicción con texto y otra sin texto y las combina con la escala de guía *w*. Al final, el decodificador del VAE convierte el latente limpio en una imagen de 512 × 512 píxeles. Abajo, en violeta: para entrenar, el codificador del VAE comprime las fotos al mismo espacio.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html#07-diagrama-4))

Toda la difusión ocurre en el latente, y solo al final se decodifica a píxeles. La red que quita ruido fue durante años una **U-Net** (una red convolucional con forma de U que reduce la imagen y la vuelve a agrandar). Desde 2023 muchos modelos la reemplazan por un **Transformer de difusión** (*Diffusion Transformer*, DiT), que corta el latente en parches y los procesa con atención: la misma idea del ViT, ahora para generar. Los modelos más recientes cambian además la fórmula del ruido por variantes como el ajuste de flujos (*flow matching*), que recorren el camino del ruido a la imagen en menos pasos, pero la estructura es la de la figura.

## Audio, voz y video

Las mismas ideas se extienden a otros tipos de datos, siempre con la pregunta de cómo convertirlos en tokens o en un latente.

- **Reconocer voz.** El sonido se convierte en un **espectrograma** (*spectrogram*), una imagen de qué frecuencias suenan en cada instante, que se procesa como una imagen. Whisper, publicado por OpenAI en 2022 y entrenado con 680.000 horas de audio, usa un codificador que lee el espectrograma y un decodificador que escribe el texto token por token.
- **Generar voz y música.** Un **códec neuronal de audio** (*neural audio codec*) comprime el sonido en una secuencia de tokens discretos, decenas por segundo. Con eso, generar audio se vuelve el mismo problema del capítulo 6: predecir el siguiente token, solo que el token es un pedazo de sonido. Los asistentes de voz que responden sin pasar por texto trabajan así.
- **Video.** Un video es una pila de imágenes en el tiempo. Los generadores de video recientes cortan esa pila en **parches de espacio y tiempo** (*spacetime patches*), cubos pequeños que abarcan unos píxeles y unos cuadros, y los procesan con un Transformer de difusión en un latente comprimido. Es caro: unos segundos de video equivalen a cientos de imágenes que además tienen que ser coherentes entre sí.

El patrón se repite: comprimir el dato a una secuencia de vectores, procesarla con atención y, para generar, predecir el siguiente token o quitar ruido. Cómo describir bien lo que quieres para cualquier herramienta de imagen, audio o video, sin entrar en lo técnico, está en [IA generativa](https://aaramirez.github.io/ia-generativa/temario.html).

> **Un caso real.** **El buscador de fotos que entendía «rojo» pero no «sin rojo».** Un equipo de un medio digital armó un buscador para su archivo de 200.000 fotos con un modelo tipo CLIP: cada foto con su vector, cada búsqueda comparada por similitud coseno. Las búsquedas descriptivas funcionaron muy bien desde el primer día: «atardecer en la playa», «reunión en una oficina». Los problemas aparecieron con las negaciones y los conteos: «una calle sin autos» devolvía calles llenas de autos, y «tres personas» devolvía grupos de cualquier tamaño. La causa está en cómo se entrenan estos modelos: las descripciones de la web casi nunca dicen lo que *no* hay, y la palabra «autos» acerca el vector a las fotos con autos, con o sin «sin». La solución fue combinar: CLIP para encontrar candidatos y un modelo de visión y lenguaje para verificar los primeros veinte resultados con la consulta completa.

> **En la práctica.** **Antes de mandar una imagen a un modelo.** Reduce la resolución a lo que la tarea necesita: para «¿qué hay en la foto?» basta una imagen pequeña; para leer una tabla, recorta la zona de la tabla en lugar de mandar la página entera. Cada imagen gasta tokens del contexto. Si el modelo tiene que leer números o texto pequeño, verifica las respuestas contra el original en una muestra: los errores de lectura en tablas densas son el fallo más común. Y para generar imágenes, fija la semilla mientras ajustas el texto y la escala de guía, para que cada cambio se pueda comparar.

## La idea clave

Para un Transformer, una imagen, un sonido o un video son secuencias de vectores, igual que un texto: parches en lugar de palabras. CLIP pone textos e imágenes en el mismo espacio para que se puedan comparar. Y para dibujar, los modelos de difusión hacen algo distinto a escribir token por token: parten de ruido y lo quitan paso a paso, guiados por un texto. La escala de guía decide cuánto obedecen.

## Pruébate

### Pruébate

- **¿Cuántos parches da una imagen de 224 × 224 píxeles cortada en parches de 16 × 16, y qué se hace con cada uno?**
  Respuesta: 14 × 14 = 196 parches. Cada uno se aplana, se multiplica por una matriz aprendida para volverse un vector, se le suma su posición y entra al Transformer como si fuera un token.
- **¿Qué aprende CLIP y cómo lo aprende?**
  Respuesta: Aprende a poner el vector de una imagen cerca del vector de su descripción y lejos de las demás, comparando cada foto con todos los textos de un lote (aprendizaje contrastivo), con 400 millones de pares de la web.
- **¿Por qué la misma pregunta «¿De qué color es el cielo?» puede dar «azul» sin foto y «naranja» con una foto de un atardecer?**
  Respuesta: Sin foto, el modelo responde lo más probable según sus datos de texto. Con la foto, los tokens de imagen entran al contexto y la atención los usa: la respuesta depende de lo que muestran.
- **En un modelo de difusión, ¿qué aprende exactamente la red?**
  Respuesta: A estimar qué ruido tiene una imagen ruidosa, dado el número de paso (y el texto). Si se conoce el ruido, se puede restar una parte y acercarse a una imagen limpia.
- **¿Qué pasa con la escala de guía en 0, en 7 y en 20?**
  Respuesta: Con 0 el texto no influye; con 7 la imagen obedece bien y todavía hay variedad; con 20 la exageración satura los colores, endurece los contrastes y reduce la variedad.
- **¿Por qué la difusión latente es más barata?**
  Respuesta: Porque quita el ruido en un espacio comprimido por un VAE (64 × 64 × 4 números en lugar de 512 × 512 × 3, 48 veces menos) y solo al final decodifica a píxeles.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es la escala de Mel y por qué los modelos de voz usan espectrogramas de Mel en lugar de las frecuencias tal cual?
   Pista: busca «mel spectrogram» y cómo percibe el oído las frecuencias.
2. ¿En qué se diferencian un autocodificador común y uno variacional (VAE), y por qué la difusión latente necesita el segundo?
3. ¿Qué es SigLIP y en qué cambia su función de pérdida respecto de la de CLIP?
   Pista: busca «sigmoid loss for language image pre-training».
4. ¿Cómo se marca una imagen generada por IA para que se pueda reconocer después, y qué es el estándar C2PA?
   Pista: busca «content credentials C2PA».
5. ¿Por qué los modelos de difusión tienen tantos problemas para dibujar manos y escribir texto legible dentro de las imágenes?

## Para saber más

### Para saber más

- [An Image is Worth 16x16 Words (Dosovitskiy y otros, 2020)](https://arxiv.org/abs/2010.11929) · el artículo del Transformer de visión, en inglés
- [Learning Transferable Visual Models From Natural Language Supervision (Radford y otros, 2021)](https://arxiv.org/abs/2103.00020) · el artículo de CLIP, en inglés
- [High-Resolution Image Synthesis with Latent Diffusion Models (Rombach y otros, 2021)](https://arxiv.org/abs/2112.10752) · la difusión latente, en inglés
- [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/) · herramienta interactiva, en inglés
- [Ollama: modelos con visión](https://docs.ollama.com/capabilities/vision) · documentación, en inglés

---

# Razonamiento: cadenas de pensamiento y modelos que piensan antes de responder

*«¿De qué color es el cielo?» se responde en un token. «¿Cuántos MB ocupan las fotos del cielo que tomó una cámara durante el día?» no: hay que contar, restar y multiplicar. Este capítulo muestra por qué escribir los pasos intermedios ayuda al modelo a acertar, y cómo se entrena a un modelo para que piense antes de responder.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html.

## La cadena de pensamiento: «pensemos paso a paso»

La pregunta del curso es fácil, incluso para Colibrí, el modelo de juguete: después de «El cielo es», «␣azul» es el token más probable y sale en un solo paso del bucle del capítulo 6. Ahora cambiemos a una pregunta que exige trabajar:

> Una cámara fotografía el cielo cada 20 minutos, desde las 6:00 hasta las 18:00, ambas incluidas. Cada foto ocupa 4 MB. Se borran las fotos tomadas antes de las 7:00 y después de las 17:00. ¿Cuántos MB quedan?

La respuesta es 124 MB, pero para llegar hay cinco pasos: contar las fotos (37, no 36, porque se cuentan las dos puntas), restar las 3 de la mañana y las 3 de la tarde y multiplicar por 4. Si le pides al modelo que responda solo con el número, tiene que hacer todo eso antes de escribir el primer token. Muchas veces se equivoca, y casi siempre del mismo modo: «144», que sale de 12 horas × 3 fotos × 4 MB.

En 2022, un equipo de Google mostró que si en el ejemplo se escriben los pasos intermedios antes de la respuesta, el modelo imita el formato y acierta mucho más. Lo llamaron **cadena de pensamiento** (*chain of thought*, CoT). Con su modelo más grande, el porcentaje de problemas de matemática escolar resueltos pasó de cerca del 18 % al 57 %. Ese mismo año otro equipo encontró algo aún más simple: bastaba con agregar al final de la pregunta la frase «pensemos paso a paso» (*let's think step by step*). En una prueba de problemas aritméticos, un modelo de entonces pasó del 18 % al 79 % de aciertos con solo esas palabras.

> **Imagínalo así.** Es la diferencia entre hacer una cuenta larga de memoria y hacerla en papel. De memoria, tienes que sostener todos los resultados parciales en la cabeza a la vez, y uno se pierde. En papel, escribes «37 fotos» y ya no tienes que recordarlo: está ahí, a la vista, para el paso siguiente.

*Diagrama: **Respuesta directa frente a cadena de pensamiento.** Arriba, la pregunta entra al modelo y sale de una vez «144 MB», equivocada: los cinco pasos tuvieron que ocurrir dentro de una sola pasada por las capas. Abajo, con «pensemos paso a paso», el modelo escribe cinco pasos; cada paso escrito vuelve a entrar al contexto y el siguiente se apoya en él. Sale «124 MB», correcta, después de unos 160 tokens en lugar de 6. Los colores son los del mapa del curso: naranja para lo que entra, azul para las capas y rosa para lo que sale.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-diagrama-1))

Un detalle importante del estudio original: la cadena de pensamiento casi no ayudaba a los modelos pequeños. Por debajo de cierto tamaño, el modelo escribía pasos con apariencia razonable pero equivocados, y el resultado no mejoraba. La ganancia aparecía con los modelos más grandes de la época, y fue uno de los ejemplos que alimentaron el debate sobre las capacidades emergentes del capítulo 4.

> **Laboratorio interactivo: El mismo problema, con y sin cadena de pensamiento**
>
> El modelo de juguete resuelve 50 veces el problema de la cámara de dos maneras: respondiendo de una vez y escribiendo los pasos. Cada punto es un intento; verde si acierta. Cambia el tamaño del modelo y pulsa «Otros 50 intentos». Debajo de cada columna hay un intento fallido: mira en qué paso empezó el error y cómo se arrastra hasta el final.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-lab-1

## Por qué funciona: más cómputo por respuesta

Hay una explicación mecánica, y es la más útil. Un Transformer hace una **cantidad fija de cálculo por cada token**: la entrada pasa por todas sus capas una vez, y sale una distribución para el siguiente token. No puede «pensar más tiempo» antes de escribir un token difícil. Si un problema necesita más cálculo del que cabe en una pasada, la respuesta directa no tiene dónde hacerlo.

Escribir pasos intermedios cambia eso de dos maneras:

- **Más pasadas.** Cada token de la cadena es otra pasada completa por el modelo. Una cadena de 160 tokens le da al problema 160 veces más cálculo que una respuesta de un token.
- **Memoria de trabajo.** Lo que el modelo escribe vuelve a entrar al contexto, y la atención (capítulo 3) lo puede consultar. El resultado parcial «37 fotos» queda guardado en el texto, en lugar de tener que sostenerse dentro de los vectores de una sola pasada.

> **Imagínalo así.** Piensa en una calculadora que solo puede hacer una operación por vez y no tiene memoria. Para una cuenta larga necesitas una hoja: haces una operación, anotas el resultado, haces la siguiente con lo anotado. La cadena de pensamiento es la hoja del modelo, y cada token escrito es una operación más.

Esa idea tiene una consecuencia práctica: **pensar cuesta**. La cadena se cobra como cualquier otro token de salida y tarda lo que tarda generarla. En el laboratorio anterior, la cadena gasta entre 25 y 30 veces más tokens que la respuesta directa. Para preguntas de un solo paso, como la del color del cielo, es gasto sin beneficio.

La otra cara de la moneda: que el texto de la cadena ayude no quiere decir que sea una descripción fiel de cómo el modelo llegó a la respuesta. Lo veremos en la última sección.

## Autoconsistencia: varias cadenas y votar

Si una cadena de pensamiento acierta el 60 % de las veces, ¿qué pasa si generas varias y te quedas con la respuesta más repetida? La idea se llama **autoconsistencia** (*self-consistency*) y se publicó también en 2022. Se generan *N* cadenas con temperatura mayor que cero (capítulo 6), para que cada una tome un camino distinto, y se vota por mayoría entre sus respuestas finales.

Funciona porque los caminos correctos tienden a coincidir y los errores tienden a dispersarse. Hay una sola manera de llegar a 124 MB, pero muchas de equivocarse: 144 si se cuentan 36 fotos, 136 si se olvida restar la tarde, 128 si se cuenta mal la mañana. Con suficientes cadenas, la respuesta correcta gana aunque cada cadena por separado falle a menudo. En el artículo original, el método subió en 18 puntos el acierto del modelo más grande en problemas de matemática escolar.

*Diagrama: **Autoconsistencia.** La misma pregunta se envía cinco veces al modelo con temperatura 0,8 y semillas distintas, y salen cinco cadenas diferentes. Sus respuestas finales son 124, 144, 124, 136 y 124. Se cuentan los votos y gana 124, con tres de cinco, aunque dos cadenas se equivocaron.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-diagrama-2))

> **Imagínalo así.** Es pedirle la misma cuenta a cinco personas por separado. Si tres llegan a 124 y las otras dos a resultados distintos entre sí, confías en el 124. No porque la mayoría siempre tenga razón, sino porque es raro que varios se equivoquen exactamente igual.

Tiene dos límites. El primero es el costo: cinco cadenas cuestan cinco veces más. El segundo es más sutil: si el error más común es más frecuente que la respuesta correcta, votar lo amplifica. Por eso sirve para problemas con una respuesta final que se pueda comparar (un número, una opción, una clasificación) y no para textos libres, donde no hay dos respuestas iguales para contar.

> **Laboratorio interactivo: Votar entre varias cadenas**
>
> Cada cadena acierta con la probabilidad que elijas; si falla, cae en uno de los errores típicos del problema de la cámara. Mueve el número de cadenas y mira la ronda concreta, los votos y la curva de precisión calculada con 5.000 rondas simuladas. Después baja la probabilidad de acierto por debajo de 30 % y mira qué pasa con el voto.
>
> Las respuestas finales de cada cadena en esta ronda (la correcta es 124):
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-lab-3

### Práctica (en la terminal): Autoconsistencia con un modelo local

Vas a pedirle a un modelo pequeño el problema de la cámara siete veces, con cadena de pensamiento, temperatura 0,8 y semillas distintas, y a votar. Necesitas [Ollama](https://ollama.com/download) con `llama3.2:1b` (`ollama pull llama3.2:1b`). Guarda el script como `votar.py`:

```
import json, re, urllib.request
from collections import Counter

URL = "http://localhost:11434/api/generate"
PROBLEMA = ("Una cámara fotografía el cielo cada 20 minutos, desde las 6:00 hasta "
            "las 18:00, ambas incluidas. Cada foto ocupa 4 MB. Se borran las fotos "
            "tomadas antes de las 7:00 y después de las 17:00. ¿Cuántos MB quedan? "
            "Piensa paso a paso y termina con una línea 'Respuesta: <número>'.")

def pedir(semilla):
    cuerpo = {"model": "llama3.2:1b", "prompt": PROBLEMA, "stream": False,
              "options": {"temperature": 0.8, "seed": semilla, "num_predict": 400}}
    pedido = urllib.request.Request(URL, data=json.dumps(cuerpo).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido) as r:
        return json.load(r)["response"]

respuestas = []
for semilla in range(1, 8):
    texto = pedir(semilla)
    hallado = re.findall(r"Respuesta:\s*\**\s*(\d+)", texto)
    final = hallado[-1] if hallado else "?"
    respuestas.append(final)
    print(f"semilla {semilla}: {final}")

ganadora, votos = Counter(respuestas).most_common(1)[0]
print(f"Votos: {dict(Counter(respuestas))} → gana {ganadora} con {votos} de 7")
```

```
# Windows
python votar.py

# macOS y Linux
python3 votar.py
```

1. Mira las siete respuestas y cuál gana la votación.
2. Cambia `temperature` a 0 y vuelve a ejecutar.

**Qué observar:** con temperatura 0,8 las cadenas toman caminos distintos y las respuestas varían; el voto suele ser más estable que cualquier respuesta suelta. Un modelo de 1.000 millones de parámetros se equivoca mucho en este problema, y si el error más común es más frecuente que el 124, el voto lo elige: es el límite que muestra el laboratorio. Con temperatura 0 las siete cadenas salen iguales y votar no agrega nada. Los números exactos dependen del modelo y de la versión.

## Modelos de razonamiento entrenados con refuerzo y recompensas verificables

Pedir «pensemos paso a paso» funciona, pero el modelo solo imita cadenas que vio en sus datos. En septiembre de 2024, OpenAI presentó o1, el primero de una familia de **modelos de razonamiento** (*reasoning models*): modelos entrenados para generar, antes de la respuesta, una cadena de pensamiento larga, a veces de miles de tokens. En enero de 2025, DeepSeek publicó R1 con sus pesos y un artículo que explica la receta, y desde entonces casi todos los laboratorios ofrecen modelos así.

La receta usa el **aprendizaje por refuerzo** (*reinforcement learning*, RL), que en el capítulo 5 apareció para el RLHF; el algoritmo en detalle está en [Aprendizaje por refuerzo](https://aaramirez.github.io/aprendizaje-por-refuerzo/temario.html). La diferencia está en de dónde sale la recompensa. En el RLHF, un modelo de recompensa imita el gusto humano, y se puede engañar. Aquí se usan **recompensas verificables** (*verifiable rewards*): problemas cuya respuesta se puede comprobar con un programa, como un resultado de matemática que se compara con el correcto o un código que se corre contra sus pruebas.

> **Imagínalo así.** Es como entrenar a un estudiante con exámenes de respuesta única y una plantilla de corrección. Nadie le dice cómo resolver: escribe lo que quiera en la hoja de borrador, y solo se mira el número final. Con miles de exámenes, el estudiante descubre por su cuenta qué hábitos le hacen acertar: releer el enunciado, verificar, probar otro camino cuando algo no cierra.

*Diagrama: **El ciclo de entrenamiento con recompensas verificables.** ① Un problema con respuesta comprobable entra al modelo, que ② genera ocho intentos, cada uno con su cadena. ③ Un verificador, que es un programa, revisa solo la respuesta final y da recompensa 1 o 0. ④ Cada intento se compara con el promedio de su grupo: los que acertaron quedan por encima y los que fallaron, por debajo. ⑤ Se actualizan los pesos para que las cadenas con ventaja positiva sean más probables, y el ciclo se repite con otro problema. El violeta marca el entrenamiento, como en el mapa del curso.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-diagrama-3))

El algoritmo que popularizó DeepSeek se llama **GRPO** (*Group Relative Policy Optimization*, optimización de política relativa al grupo). Su idea central está en el paso ④: en lugar de entrenar otro modelo para estimar qué tan buena es cada respuesta, compara cada intento con el promedio de los intentos del mismo problema. Si cuatro de ocho acertaron, los cuatro correctos reciben ventaja positiva y los cuatro incorrectos, negativa.

Lo llamativo del artículo de R1 es lo que pasó con una versión entrenada solo con refuerzo, sin ejemplos de cadenas escritos por personas. Durante el entrenamiento, sus respuestas se alargaron solas, de cientos a miles de tokens, y aparecieron conductas que nadie le enseñó: revisar un paso, escribir «espera, revisemos esto» y cambiar de camino. Su acierto en un examen de matemática de competencia subió del 16 % al 71 %. El modelo final combina las dos cosas: unos pocos ejemplos de cadenas legibles para empezar y mucho refuerzo después.

El límite de la receta está en su nombre: sirve donde la respuesta se puede verificar. Matemática, programación y lógica avanzaron mucho; en tareas sin una respuesta comprobable, como redactar o aconsejar, la ganancia es menor y se sigue dependiendo de las preferencias humanas.

## Escalar en el momento de responder: el presupuesto de pensamiento

El capítulo 4 mostró las leyes de escala del entrenamiento: más parámetros, más datos y más cómputo bajan la pérdida. Los modelos de razonamiento abrieron una segunda escala: el **cómputo en el momento de responder** (*test-time compute*). Para un mismo modelo, dejarlo pensar más tokens antes de responder sube su acierto en problemas difíciles, y la mejora sigue, aproximadamente, una línea recta cuando el presupuesto se dibuja en escala logarítmica: cada vez que se multiplica el pensamiento por un factor, se gana una cantidad parecida de puntos, hasta que se satura.

Por eso muchas APIs y modelos abiertos dejan elegir el **presupuesto de pensamiento** (*thinking budget*): un máximo de tokens de pensamiento, o un nivel como bajo, medio y alto. Es una perilla de precio y velocidad:

- Más presupuesto, más acierto en problemas difíciles, hasta un techo.
- Más presupuesto, más latencia: miles de tokens de pensamiento a 60 tokens por segundo son minutos de espera.
- Más presupuesto, más costo: los tokens de pensamiento se cobran como tokens de salida, aunque no se muestren.
- Para problemas fáciles, el presupuesto alto es puro desperdicio: el modelo ya acertaba sin pensar.

> **Laboratorio interactivo: El presupuesto de pensamiento**
>
> Elige el tipo de problema y mueve el presupuesto de pensamiento. La curva muestra la precisión esperada en escala logarítmica (cada marca multiplica los tokens por 8). Abajo, el tiempo de respuesta y el costo por pregunta y por mil preguntas, con una velocidad y un precio de ejemplo. Compara cuánto gana cada multiplicación del presupuesto en un problema fácil y en uno difícil.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-lab-2

### Práctica (en la terminal): Un modelo local que piensa antes de responder

Vas a darle el problema de la cámara a un modelo de razonamiento local con el pensamiento activado y desactivado, y a medir los tokens, el tiempo y la respuesta. Necesitas [Ollama](https://ollama.com/download) en una versión reciente y el modelo `qwen3:1.7b`, que admite el campo `think` (unos 1,4 GB). Guarda el script como `pensar.py`:

```
import json, urllib.request

URL = "http://localhost:11434/api/generate"
PROBLEMA = ("Una cámara fotografía el cielo cada 20 minutos, desde las 6:00 hasta "
            "las 18:00, ambas incluidas. Cada foto ocupa 4 MB. Se borran las fotos "
            "tomadas antes de las 7:00 y después de las 17:00. ¿Cuántos MB quedan? "
            "Responde con el número.")

def pedir(pensar):
    cuerpo = {"model": "qwen3:1.7b", "prompt": PROBLEMA, "stream": False,
              "think": pensar, "options": {"temperature": 0.6, "seed": 1}}
    pedido = urllib.request.Request(URL, data=json.dumps(cuerpo).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido) as r:
        return json.load(r)

for pensar in (False, True):
    r = pedir(pensar)
    pensamiento = r.get("thinking") or ""
    print(f"--- think={pensar}")
    print(f"tokens generados: {r['eval_count']}, segundos: {r['total_duration'] / 1e9:.1f}")
    print(f"pensamiento: {len(pensamiento)} caracteres")
    print(f"comienzo del pensamiento: {pensamiento[:300]!r}")
    print(f"respuesta: {r['response'].strip()[:200]}\n")
```

```
# Windows
ollama pull qwen3:1.7b
python pensar.py

# macOS y Linux
ollama pull qwen3:1.7b
python3 pensar.py
```

1. Compara los tokens generados, los segundos y la respuesta con y sin pensamiento.
2. Lee el comienzo del pensamiento: busca si cuenta las fotos de las dos puntas.
3. Cambia `seed` a 2 y 3 y vuelve a ejecutar.

**Qué observar:** sin pensamiento, la respuesta llega rápido y con pocos tokens, y es más probable que diga 144. Con pensamiento, el modelo genera cientos o miles de tokens antes de responder, tarda bastante más y casi siempre llega a 124. Es el intercambio de esta sección: acierto a cambio de tiempo y tokens. Algunos modelos, como `gpt-oss`, aceptan en `think` los niveles `"low"`, `"medium"` y `"high"` en lugar de verdadero o falso; los valores que admite cada uno se ven con la API `/api/show`.

## Herramientas dentro del razonamiento: buscar, calcular, ejecutar código

Un modelo que piensa sigue teniendo los límites de un modelo de lenguaje: hace mal las cuentas largas «de cabeza» (en parte por cómo se tokenizan los números, capítulo 1) y no sabe nada posterior a sus datos de entrenamiento. La solución es dejarlo usar **herramientas** (*tools*): una calculadora, un intérprete de Python, un buscador web.

La idea se exploró en 2022 con dos líneas de trabajo. Una hacía que el modelo escribiera un pequeño programa en lugar de la cuenta, y que la computadora lo ejecutara. La otra, llamada ReAct (*reasoning and acting*, razonar y actuar), alternaba pensamientos, acciones y observaciones: «pienso que necesito buscar X», «busco X», «leo el resultado», «pienso de nuevo». Los modelos de razonamiento actuales lo hacen dentro de su cadena: deciden en medio del pensamiento que conviene ejecutar código o buscar, reciben el resultado en su contexto y siguen pensando con él. Muchos se entrenan con el mismo refuerzo de la sección anterior, ahora con las herramientas disponibles durante el entrenamiento.

> **Imagínalo así.** Es la diferencia entre un experto que responde de memoria y uno que, a mitad de la explicación, dice «déjame verificarlo», abre la planilla, hace la cuenta y sigue hablando con el número correcto. Lo valioso no es que sepa hacer la cuenta, sino que sepa cuándo no confiar en su memoria.

*Diagrama: **Razonar con una herramienta.** Los participantes están arriba y el tiempo corre hacia abajo. ① El usuario pregunta cuántos MB ocupan las fotos si la cámara dispara cada 7 minutos de 5:43 a 19:12. ② El modelo piensa que contar a mano con esos horarios es fácil de errar y ③ pide ejecutar una línea de Python. ④ La herramienta devuelve 464 y el resultado entra al contexto del modelo, que ⑤ lo verifica con una cuenta aproximada y ⑥ responde. A la derecha, las fases: pensar, actuar y verificar.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html#08-diagrama-4))

El ciclo de pensar, actuar y observar es la base de los **agentes** (*agents*), sistemas que encadenan muchas llamadas a herramientas para cumplir una tarea. Cómo se definen las herramientas, cómo se conectan con un producto y cómo se controla lo que el modelo puede hacer con ellas está en [Aplicaciones con IA](https://aaramirez.github.io/aplicaciones-con-ia/temario.html). Lo que importa aquí es el porqué interno: la herramienta le da al modelo cómputo exacto e información fresca que sus pesos no tienen.

## Lo que el razonamiento visible dice y no dice de lo que hace el modelo

Leer la cadena de pensamiento es tentador: parece una ventana a la mente del modelo. Lo es solo en parte. Lo que el modelo escribe es texto generado, igual que la respuesta, y no tiene por qué describir con fidelidad el cálculo que de verdad produjo el resultado dentro de sus capas. Los investigadores llaman a esto el problema de la **fidelidad** (*faithfulness*) del razonamiento.

Hay evidencia concreta. En un estudio de 2023 se agregaban a los ejemplos de una pregunta pistas sesgadas, como que la respuesta correcta siempre era la (A). Los modelos se dejaban llevar por la pista y elegían (A), pero en su cadena justificaban la elección con argumentos sobre el contenido, sin mencionar la pista. En otro estudio, de 2025, se dio a varios modelos de razonamiento una pista sobre la respuesta; cuando la usaban, la mencionaban en su pensamiento solo en una minoría de los casos.

> **Imagínalo así.** Es como pedirle a alguien que explique por qué eligió un restaurante. La explicación («tiene buena comida, queda cerca») puede ser sincera y aun así no ser la razón real (pasó por la puerta y le gustó el olor). Las explicaciones que damos después no siempre son el mecanismo que decidió.

Eso no quiere decir que la cadena no sirva:

- **Sí dice** qué pasos escribió el modelo, y esos pasos sí influyen en la respuesta: si se corrompe un paso a mano, la respuesta suele cambiar. Sirve para encontrar errores: si la cadena dice «12 × 3 = 36 fotos», ahí está el problema.
- **No garantiza** que el modelo no haya usado otra información que no menciona, ni que sus justificaciones sean las verdaderas causas.
- **Es valiosa para la supervisión**: leer las cadenas permite detectar intentos de hacer trampa en una tarea, como modificar las pruebas en lugar de arreglar el código. Por eso se discute evitar entrenar a los modelos para que su pensamiento «parezca bien», ya que podrían aprender a esconder lo que hacen.

Algunos proveedores muestran el pensamiento completo; otros solo un resumen o nada, y aun así lo cobran. Los temas de transparencia y supervisión de la IA se tratan en [IA responsable](https://aaramirez.github.io/ia-responsable/temario.html).

> **Un caso real.** **El clasificador que pensaba de más.** Un equipo de soporte usaba un modelo para clasificar tickets en doce categorías. Cuando salió una versión de razonamiento del mismo proveedor, la activaron con presupuesto alto, esperando mejores resultados. La precisión subió apenas un punto, pero el tiempo por ticket pasó de un segundo a doce y la factura mensual se multiplicó por ocho: cada ticket generaba miles de tokens de pensamiento que nadie leía. Revisaron las cadenas de una muestra y vieron que el modelo daba vueltas sobre casos simples. Volvieron al modelo sin razonamiento para la clasificación y reservaron el de razonamiento para los tickets que el primero marcaba con baja confianza, que eran uno de cada diez.

> **En la práctica.** **Cuándo pedir que el modelo piense.** Activa el razonamiento, o pide la cadena de pensamiento, cuando la tarea tiene varios pasos dependientes: cuentas, lógica, planificación, depuración de código, análisis de un contrato con condiciones. No lo actives para extraer un dato, clasificar, traducir o resumir: pagas más y esperas más por casi lo mismo. Si la respuesta final se puede comparar, la autoconsistencia con tres a cinco cadenas suele valer la pena antes que subir el presupuesto de un solo intento. Y si el resultado depende de una cuenta o de un dato actual, dale una herramienta: el modelo que verifica con código se equivoca menos que el que razona de memoria.

## La idea clave

Pensar en voz alta es cómputo extra que el modelo usa para acertar. Cada token escrito es otra pasada por las capas y deja un resultado a la vista para el paso siguiente. Varias cadenas con voto, más presupuesto de pensamiento y herramientas compran más acierto con más tokens y más tiempo. Y lo que el modelo escribe al pensar ayuda a encontrar errores, pero no es una transcripción fiel de lo que pasa dentro.

## Pruébate

### Pruébate

- **¿Por qué un Transformer no puede «pensar más tiempo» antes de escribir un token difícil sin escribir nada?**
  Respuesta: Porque hace una cantidad fija de cálculo por token: una pasada por sus capas. La única forma de darle más cálculo a un problema es generar más tokens, y eso es lo que hace la cadena de pensamiento.
- **¿Qué dos cosas le da al modelo escribir los pasos intermedios?**
  Respuesta: Más pasadas de cálculo (una por cada token escrito) y una memoria de trabajo: los resultados parciales quedan en el contexto y la atención los puede consultar en los pasos siguientes.
- **En la autoconsistencia, ¿por qué hace falta temperatura mayor que cero? ¿Cuándo falla el voto?**
  Respuesta: Para que cada cadena tome un camino distinto; con temperatura 0 todas salen iguales. El voto falla si el error más común es más frecuente que la respuesta correcta, porque lo amplifica.
- **¿Qué tiene de especial una recompensa verificable frente al modelo de recompensa del RLHF?**
  Respuesta: La da un programa que comprueba el resultado (la respuesta correcta o las pruebas del código), no un modelo que imita el gusto humano. Es difícil de engañar, pero solo existe para tareas con respuesta comprobable.
- **Un problema fácil se resuelve con 98 % de acierto sin pensar. ¿Conviene un presupuesto alto?**
  Respuesta: No: la precisión casi no puede subir y el costo y la latencia crecen con cada token de pensamiento, que se cobra como salida.
- **Si la cadena de pensamiento de un modelo justifica su respuesta con argumentos razonables, ¿quiere decir que esos fueron los motivos reales?**
  Respuesta: No necesariamente. Los estudios muestran que los modelos pueden usar información (como una pista) sin mencionarla y justificar después con otros argumentos; la cadena sirve para encontrar errores, pero no es una transcripción fiel.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es el examen AIME y por qué se volvió una prueba estándar para los modelos de razonamiento?
   Pista: busca «American Invitational Mathematics Examination».
2. ¿Qué es la penalización KL que usan PPO y GRPO, y por qué impide que el modelo entrenado se aleje demasiado del original?
   Pista: busca «KL divergence penalty RLHF».
3. ¿Qué es el árbol de pensamientos (*tree of thoughts*) y en qué se parece a la búsqueda en haz?
   Pista: busca «tree of thoughts Yao 2023».
4. ¿Qué dice la ley de Goodhart y qué ejemplos de *reward hacking* se han documentado en sistemas de aprendizaje por refuerzo, dentro y fuera de los modelos de lenguaje?
5. ¿Qué son los modelos de recompensa de procesos (*process reward models*), que califican cada paso de la cadena en lugar del resultado final?

## Para saber más

### Para saber más

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (Wei y otros, 2022)](https://arxiv.org/abs/2201.11903) · el artículo de la cadena de pensamiento, en inglés
- [Self-Consistency Improves Chain of Thought Reasoning (Wang y otros, 2022)](https://arxiv.org/abs/2203.11171) · autoconsistencia, en inglés
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (2025)](https://arxiv.org/abs/2501.12948) · la receta de un modelo de razonamiento abierto, en inglés
- [Language Models Don't Always Say What They Think (Turpin y otros, 2023)](https://arxiv.org/abs/2305.04388) · la fidelidad del razonamiento, en inglés
- [Ollama: pensamiento](https://docs.ollama.com/capabilities/thinking) · el campo think de la API, en inglés

---

# Evaluar modelos: benchmarks, contaminación, personas y jueces

*Cada modelo nuevo llega con una tabla de números donde gana en casi todo. Este capítulo abre esa tabla: qué mide cada benchmark, por qué se satura, cómo se cuela el examen en los datos de entrenamiento, qué aportan las arenas de personas y los modelos jueces, y cuánto de una diferencia es solo ruido.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html.

## Qué es un benchmark: preguntas, respuestas y una métrica

En los capítulos anteriores seguiste la pregunta del curso, «¿De qué color es el cielo?», por dentro del modelo: se partió en tokens, se volvió vectores, pasó por las capas de atención y salió, muestreada token por token, como «El cielo es azul.». Ahora la pregunta cambia de lado: ya no es «cómo responde el modelo», sino **«qué tan bien responde, y comparado con qué»**.

> **Imagínalo así.** Un examen de admisión a la universidad no mide la inteligencia de nadie. Mide cuántas preguntas de ese examen, en ese formato y con ese tiempo, responde bien una persona un día dado. Sirve para comparar a miles de aspirantes con la misma vara, y aun así todos conocemos a alguien que sacó un puntaje altísimo porque practicó con los exámenes de años anteriores. Un benchmark es exactamente eso para un modelo.

Un **benchmark** (*benchmark*, prueba de referencia) tiene tres piezas: un **conjunto de preguntas** (*dataset*), las **respuestas esperadas** (o una forma de comprobarlas, como pruebas unitarias para el código) y una **métrica** (*metric*) que convierte las respuestas del modelo en un número, casi siempre el porcentaje de aciertos. Entre esas piezas hay una cuarta que casi nunca aparece en la tabla y que decide mucho: el **protocolo** (*evaluation protocol*), es decir, cómo se le hace la pregunta al modelo.

El protocolo incluye la plantilla del prompt, cuántos ejemplos resueltos se le muestran antes (*few-shot*, con pocos ejemplos, o *zero-shot*, sin ejemplos), si se le pide razonar paso a paso, la temperatura, cuántos tokens puede gastar pensando y cómo se **extrae** la respuesta del texto que genera. Esto último parece un detalle y no lo es: si la respuesta correcta es «B» y el modelo escribe «La opción correcta es la b)», un extractor estricto lo cuenta como error.

*Diagrama: **De una pregunta a un número con margen.** Se lee de izquierda a derecha. Cada pregunta del conjunto pasa por la plantilla del protocolo (con sus ejemplos y su formato), llega al modelo, que genera un texto; un extractor saca la respuesta y la métrica la compara con la esperada. Abajo, en rojo, los puntos donde se cuela la variación: el formato del prompt, la semilla del muestreo, el extractor y el tamaño del conjunto, que fija el margen de error del número final.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html#09-diagrama-1))

Hay dos grandes familias de métricas. Las de **respuesta verificable** comparan contra algo exacto: la letra de una opción múltiple, el número final de un problema, el código que pasa sus pruebas. Son baratas y repetibles. Las de **respuesta abierta** (un resumen, una explicación, una conversación) no tienen una única respuesta correcta y necesitan un juez: una persona o un modelo. Las dos aparecen en este capítulo.

Para el código y los agentes se usan métricas propias. **pass@k** (*pass at k*) es la probabilidad de que al menos una de *k* respuestas generadas pase las pruebas: con *k* = 1 mide si acierta a la primera; con *k* = 10, si acierta en alguno de diez intentos, que es mucho más fácil. Su pariente **pass^k** (*pass hat k*), propuesta en 2024 con el benchmark de agentes τ-bench, pide lo contrario: que acierte en **todos** los *k* intentos. Un agente que resuelve una tarea 7 de cada 10 veces tiene un pass@1 de 70 %, pero su pass^8 es apenas 0,7⁸ ≈ 6 %: para un sistema que tiene que funcionar siempre, la segunda cifra es la que importa.

## Los más citados: conocimiento, matemática, código, agentes

Las tablas de los anuncios repiten unos pocos nombres. No hace falta memorizarlos, pero sí saber qué tipo de habilidad mide cada familia y qué tamaño tiene, porque el tamaño fija cuánto se puede confiar en una diferencia.

| Familia | Ejemplos (año) | Qué mide | Tamaño aproximado |
|---|---|---|---|
| Conocimiento general | MMLU (2020), MMLU-Pro (2024) | Opción múltiple de 57 materias, de derecho a virología | unas 14.000 preguntas de prueba |
| Conocimiento experto | GPQA (2023), su subconjunto Diamond | Preguntas de biología, física y química que no se resuelven buscando en la web | 198 en Diamond |
| Matemática escolar | GSM8K (2021) | Problemas de palabras de primaria y secundaria | 1.319 de prueba |
| Matemática de competencia | MATH (2021), AIME | Problemas de olimpiada; el AIME es un examen real de 15 problemas | 30 problemas por año en el AIME |
| Código | HumanEval (2021), LiveCodeBench | Funciones que deben pasar pruebas unitarias | 164 en HumanEval |
| Ingeniería de software | SWE-bench (2023), SWE-bench Verified (2024) | Arreglar un *issue* real de un repositorio de GitHub | 500 en Verified |
| Agentes | τ-bench (2024), GAIA (2023), Terminal-Bench | Completar tareas con herramientas, en varios pasos | de decenas a cientos de tareas |
| Lo más difícil | Humanity's Last Exam (2025) | Preguntas de expertos en el borde del conocimiento | unas 2.500 públicas |

Los tamaños vienen de los artículos originales y de las páginas públicas de cada benchmark; los resultados de cada modelo cambian cada mes, así que este capítulo no da ninguno. Si quieres ver resultados actuales con su fecha, el tablero público de [Epoch AI](https://epoch.ai/benchmarks) los recopila con la metodología de cada uno.

Fíjate en la última columna. Una diferencia de un punto en MMLU son unas 140 preguntas: puede significar algo. Un punto en el AIME de un año no existe: cada problema vale 3,3 puntos. En GPQA Diamond, un problema vale medio punto, y la diferencia entre dos modelos que aciertan el 70 % puede ser de solo cuatro preguntas. La sección de varianza vuelve sobre esto con un laboratorio.

La evolución de la tabla también cuenta una historia. Los primeros benchmarks medían si el modelo **sabía** (conocimiento), después si **razonaba** (matemática con pasos), después si **producía algo que funciona** (código con pruebas) y, desde 2024, si **actúa** (agentes que usan herramientas y terminan una tarea). Cada familia nació porque la anterior dejó de distinguir entre los mejores modelos.

## Saturación y contaminación: cuando el examen ya estaba en los datos

Un benchmark se **satura** (*saturation*) cuando los mejores modelos sacan puntajes tan altos que ya no se distinguen entre sí. MMLU y GSM8K pasaron de ser difíciles a tener a los mejores modelos por encima del 90 % en unos cuatro años. Arriba de cierto punto, lo que queda por acertar son en buena parte **preguntas mal hechas**: un estudio de 2024 revisó a mano una muestra de MMLU, estimó que cerca del 6,5 % de sus preguntas tiene errores en la respuesta esperada o en el enunciado, y en la materia de virología encontró errores en el 57 % de las revisadas ([Are We Done with MMLU?](https://arxiv.org/abs/2406.04127)). Un modelo que «sube» de 91 a 93 en un examen con 6 % de errores puede estar aprendiendo las respuestas equivocadas.

La **contaminación** (*data contamination*) es más grave: las preguntas del benchmark, o sus respuestas, estaban en los datos de entrenamiento. Nadie tiene que hacer trampa a propósito. Los modelos se preentrenan con billones de tokens de la web (capítulo 4), y la web está llena de copias de los benchmarks: repositorios con los datos, foros donde se discuten las soluciones, páginas que los traducen. Un modelo que vio la pregunta y su respuesta puede acertarla de memoria, sin la habilidad que la pregunta pretendía medir.

> **Imagínalo así.** Si el examen final de un curso es siempre el mismo y circula entre los estudiantes, la nota deja de medir cuánto aprendieron y empieza a medir quién consiguió la copia. El profesor no lo nota mirando las notas: lo nota cuando cambia las preguntas y el promedio se cae.

Eso es justo lo que se hace para detectarla. En 2024, un equipo escribió **GSM1k**, unos 1.250 problemas nuevos con el mismo estilo y la misma dificultad que GSM8K, y comparó: varias familias de modelos perdieron hasta 8 puntos con las preguntas nuevas, y la caída se relacionaba con cuánto «recordaba» cada modelo los problemas originales; los modelos más avanzados, en cambio, casi no cayeron ([el estudio](https://arxiv.org/abs/2405.00332)). Las defensas que se usan hoy son de cuatro tipos:

- **Detección por solapamiento**: buscar en los datos de entrenamiento secuencias largas idénticas a las del benchmark (por ejemplo, 13 tokens seguidos) y reportar el puntaje sin esas preguntas.
- **Cadenas canario** (*canary strings*): un identificador único escrito en los archivos del benchmark, para que quien arma un corpus pueda filtrarlos y para que se pueda preguntar al modelo si lo conoce.
- **Conjuntos privados o reservados** (*held-out*): parte de las preguntas nunca se publica y solo la corre quien administra el benchmark.
- **Benchmarks vivos** (*live benchmarks*), como LiveBench o LiveCodeBench: agregan preguntas nuevas cada mes y fechan cada una. Así se puede mirar solo lo publicado **después** de la fecha de corte de los datos del modelo, que no pudo haberlo visto.

*Diagrama: **Cómo el examen llega a los datos.** La línea de tiempo corre hacia la derecha. El benchmark se publica, se copia en repositorios, foros y traducciones, y esas copias entran en el rastreo de la web que se usa para preentrenar. El modelo tiene una fecha de corte de datos: todo lo que se publicó antes pudo verlo. A la derecha de la fecha de corte, las preguntas de un benchmark vivo son las únicas que el modelo seguro no vio, y su puntaje en ellas es el más limpio.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html#09-diagrama-2))

Detrás de la saturación y la contaminación hay un principio con nombre propio, la **ley de Goodhart** (*Goodhart's law*): cuando una medida se convierte en objetivo, deja de ser una buena medida. Si un laboratorio sabe que su modelo se juzgará por cinco números, todo su proceso empuja, aunque sea sin querer, hacia esos cinco números: los datos que elige, los ajustes que prueba, la versión que publica.

## Evaluación humana y arenas de comparación

Para las respuestas abiertas, el juez de referencia es una persona. Pedirle a una persona una nota de 1 a 10 funciona mal: cada quien usa la escala a su manera y la misma persona cambia de criterio en una tarde. Funciona mucho mejor una **comparación por pares** (*pairwise comparison*): dos respuestas a la misma pregunta, lado a lado, y una sola decisión, «¿cuál es mejor?».

Sobre esa idea se armó en 2023 **Chatbot Arena**, hoy LMArena, la tabla de posiciones más citada. Su flujo es simple. Una persona escribe cualquier pregunta; la arena se la manda a dos modelos elegidos al azar sin decir cuáles son; la persona lee las dos respuestas y vota por una, por un empate o por «las dos son malas»; recién después se revelan los nombres. Con millones de votos, un modelo estadístico convierte las victorias y derrotas en un puntaje por modelo.

*Diagrama: **Una batalla en la arena.** Participantes arriba: la persona, la arena y dos modelos anónimos. ① La persona escribe su pregunta. ② La arena la manda a los dos modelos sin revelar cuáles son. ③ Cada modelo responde. ④ La persona ve las dos respuestas lado a lado y ⑤ vota. ⑥ Solo entonces se revelan los nombres, y el voto se suma a la tabla. Abajo, la fase de cálculo: el modelo de Bradley-Terry convierte millones de votos en un puntaje con su intervalo de confianza, y dos modelos cuyos intervalos se superponen quedan empatados.* ([ver el diagrama](https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html#09-diagrama-3))

Ese modelo estadístico se llama **Bradley-Terry** (*Bradley-Terry model*) y es primo del **Elo** del ajedrez: a cada modelo le asigna una fuerza, y la probabilidad de que A le gane a B depende solo de la diferencia de fuerzas. Una diferencia de 100 puntos significa que el de arriba gana unas 64 de cada 100 batallas; una de 20 puntos, apenas 53 de cada 100. Por eso la tabla publica un **intervalo de confianza** (*confidence interval*) junto a cada puntaje, y dos modelos cuyos intervalos se tocan están, para efectos prácticos, empatados.

### Práctica (en el navegador): Lee una tabla de la arena con sus márgenes

Vas a mirar la tabla pública de la arena y a buscar empates que el orden esconde. Solo necesitas el navegador.

1. Abre la [tabla de la arena publicada en Hugging Face](https://huggingface.co/spaces/lmarena-ai/chatbot-arena-leaderboard) (también está en el sitio de LMArena).
2. Elige una categoría (por ejemplo, texto general o código) y anota los cinco primeros modelos con su puntaje y su intervalo (aparece como «95 % CI» o como un ± junto al puntaje).
3. Para cada par de vecinos, comprueba si sus intervalos se superponen.
4. Busca la opción de control de estilo (*style control*), si está disponible, y mira si el orden cambia al activarla.

**Qué observar:** varios de los primeros puestos suelen tener intervalos que se superponen, así que su orden es, en buena parte, ruido. Si el control de estilo mueve posiciones, una parte de la ventaja venía de respuestas más largas o con más formato, no de respuestas mejores. Los modelos y los números cambian cada semana; lo que se repite es el patrón.

La arena tiene virtudes que ningún benchmark fijo tiene: las preguntas son nuevas todo el tiempo (difíciles de contaminar), vienen de gente real y miden algo cercano a «me gustó más». También tiene límites conocidos:

- **Mide preferencia, no corrección.** Una persona que pregunta por un dato que no conoce no puede verificar cuál respuesta es exacta; tiende a premiar la que suena más segura, mejor formateada y más larga. Por eso la arena agregó en 2024 un **control de estilo** que descuenta el efecto de la longitud y del formato.
- **Las preguntas no son las tuyas.** Quien vota en la arena pregunta lo que le da curiosidad, no lo que tu empresa necesita resolver.
- **Se puede optimizar para ella.** Un estudio de 2025, [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879), documentó que algunos laboratorios probaban en privado muchas variantes antes de un lanzamiento (contaron 27 de un solo laboratorio) y publicaban solo la mejor, y que los modelos cerrados recibían más batallas que los abiertos. La arena respondió públicamente al estudio, y la lección queda: una tabla de posiciones también es un objetivo, y la ley de Goodhart aplica.

## Modelos como jueces y sus sesgos

Pagar a personas para comparar miles de respuestas es lento y caro. La alternativa que se volvió estándar desde 2023 es el **modelo como juez** (*LLM-as-a-judge*): un modelo fuerte recibe la pregunta, una o dos respuestas y una rúbrica, y devuelve un veredicto. Así funcionan benchmarks como MT-Bench (80 preguntas de varias vueltas), AlpacaEval y Arena-Hard: en lugar de personas, un modelo juez compara las respuestas del modelo evaluado contra las de un modelo de referencia, y el resultado es una **tasa de victorias** (*win rate*).

El estudio que lanzó la idea ([Zheng y otros, 2023](https://arxiv.org/abs/2306.05685)) encontró que un juez fuerte coincidía con las personas más o menos tanto como dos personas coinciden entre sí. También describió sus sesgos, que siguen vigentes:

- **De posición** (*position bias*): prefiere la respuesta que lee primero (o la segunda, según el modelo).
- **De verbosidad** (*verbosity bias*): prefiere la respuesta más larga, aunque no agregue nada.
- **De autopreferencia** (*self-enhancement bias*): favorece las respuestas que se parecen a las que él mismo escribiría, por ejemplo las de su propia familia de modelos.

> **Imagínalo así.** Un jurado de un concurso de cocina que siempre prueba primero el plato de la izquierda y le pone mejor nota, o que confunde un plato abundante con un plato bueno. No es mala fe: es un sesgo sistemático, y lo bueno de que sea sistemático es que se puede medir y corregir.

Medir un sesgo es armar pares de respuestas donde se sabe que la diferencia que importa es nula. Para el de posición, se presenta el mismo par dos veces con el orden invertido: un juez sin sesgo debería elegir la misma respuesta las dos veces; si cambia de opinión al cambiar el orden, ese par se declara empate. Para el de verbosidad, se toman pares de **igual calidad** y distinta longitud (la misma respuesta con relleno agregado, por ejemplo) y se cuenta cuántas veces gana la larga: si el juez no tuviera sesgo, ganaría la mitad.

La corrección más conocida para la longitud es la de **AlpacaEval con control de longitud** (*length-controlled AlpacaEval*, 2024): se ajusta un modelo estadístico que explica cada victoria por la calidad y por la diferencia de longitud, y se reporta la tasa de victorias que tendría el modelo si sus respuestas midieran lo mismo que las de referencia. Con esa corrección, la tabla automática se parece más a la de las personas en la arena ([el artículo](https://arxiv.org/abs/2404.04475)).

> **Laboratorio interactivo: Un juez que prefiere la respuesta más larga**
>
> Cuarenta pares de respuestas a las mismas preguntas. En cada par sabes cuál es mejor de verdad y cuánto mide cada una. Mueve el sesgo de longitud del juez y el de posición, activa el orden invertido y el control de longitud, y mira tres cosas: cuántas veces gana la respuesta larga en los pares de igual calidad, cuántas veces acierta el juez y cuál de los dos modelos parece ganar.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html#09-lab-2

Cuando el juez evalúa tu propia aplicación, con tu rúbrica y contra calificaciones de tu equipo, el trabajo se llama **calibrar el juez** y está explicado en [Evaluar una aplicación con IA](https://aaramirez.github.io/aplicaciones-con-ia/16-evaluar.html), con su laboratorio. Aquí importa la otra cara: cuando una tabla pública dice «gana el 62 % de las veces según un juez automático», hay que preguntar qué juez, contra qué referencia y si se controló la longitud.

## Varianza: el mismo modelo con otra semilla o con otro prompt

Todo número de una tabla es una **estimación**: el modelo respondió una muestra de preguntas una vez, con un protocolo. Si se repite con otra semilla o con otra redacción del prompt, el número cambia. La pregunta útil no es «¿cuál sacó más?», sino «¿la diferencia es más grande que el ruido?».

> **Imagínalo así.** Si lanzas una moneda 30 veces y salen 18 caras, no concluyes que está cargada: con 30 lanzamientos, 18 es perfectamente normal. Si salen 1.800 caras en 3.000 lanzamientos, sí. La proporción es la misma (60 %); lo que cambia es cuántas veces miraste. Un benchmark de 30 preguntas es una moneda lanzada 30 veces.

Hay tres fuentes de variación, y conviene separarlas:

1. **El tamaño de la muestra.** Si el modelo acierta una fracción *p* de *n* preguntas, el **error estándar** (*standard error*) es √(*p*(1 − *p*)/*n*), y el margen al 95 % es unas dos veces eso. Con *p* = 0,7: en 198 preguntas (GPQA Diamond), el margen es de unos ±6,4 puntos; en 1.319 (GSM8K), de ±2,5; en 14.000 (MMLU), de ±0,8. El margen de una **diferencia** entre dos modelos es todavía mayor, salvo que se compare pregunta por pregunta.
2. **La semilla del muestreo.** Con temperatura mayor que cero (capítulo 6), el mismo modelo responde distinto cada vez. Por eso los reportes serios generan varias respuestas por pregunta y promedian, o reportan con temperatura cero. En los benchmarks pequeños, como el AIME, se suele reportar el promedio de muchas corridas.
3. **El protocolo.** Un estudio de 2023 cambió solo detalles de formato que no alteran el sentido (separadores, mayúsculas, espacios) en prompts con pocos ejemplos y encontró diferencias de hasta 76 puntos de exactitud en un mismo modelo abierto de 13.000 millones de parámetros ([Sclar y otros](https://arxiv.org/abs/2310.11324)). Los modelos actuales son menos frágiles, pero comparar dos modelos con protocolos distintos sigue siendo comparar dos exámenes distintos.

Una técnica que reduce mucho el ruido al comparar dos modelos es el **análisis pareado** (*paired analysis*): como los dos responden las mismas preguntas, se mira la diferencia pregunta por pregunta en lugar de comparar dos promedios sueltos. Muchas preguntas las aciertan o las fallan los dos, y no aportan ruido a la diferencia. La propuesta de agregar barras de error a toda evaluación, con estas fórmulas y su versión pareada, está en [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024).

> **Laboratorio interactivo: Leer una tabla de benchmarks con espíritu crítico**
>
> Cinco modelos en cinco benchmarks de distinto tamaño, de 30 a 14.042 preguntas. Elige un benchmark, toca dos modelos para compararlos y mueve el nivel de confianza. Las barras muestran cada puntaje con su intervalo; la lectura dice si la diferencia entre los dos cabe en el margen de error, con la cuenta suelta y con la pareada.
>
> Se usa en la página: https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html#09-lab-1

Al leer la tabla de un anuncio, estas son las preguntas que separan una diferencia real de una que cabe en el margen:

- **¿Cuántas preguntas tiene el benchmark?** Con menos de unas 500, diferencias de 2 o 3 puntos casi nunca significan nada.
- **¿Mismo protocolo para todos?** Busca la letra chica: número de ejemplos, si hubo cadena de pensamiento, si se permitieron herramientas, cuántos intentos (pass@1 o «mejor de 32»), cuánto presupuesto de pensamiento (capítulo 8).
- **¿Quién corrió los números?** Los que reporta el propio laboratorio para su modelo y para los rivales no siempre usan el mismo protocolo; los de un evaluador independiente son más comparables.
- **¿El benchmark está saturado o contaminado?** Si todos están arriba del 90 % o el benchmark tiene años en la web, mira uno vivo o uno reciente.
- **¿Mide algo parecido a tu caso?** Un modelo que lidera en matemática de olimpiada puede no ser el mejor para resumir reclamos en español.

### Práctica (en la terminal): Calcula el margen de error de una tabla

Un script de Python, solo con la biblioteca estándar, que calcula el intervalo de cada puntaje y dice si la diferencia entre dos modelos cabe en el margen. Cambia los números por los de una tabla real que encuentres.

```
import math

def margen(p, n, z=1.96):
    return z * math.sqrt(p * (1 - p) / n)

tabla = {
    "GPQA Diamond (198)": (198, {"Modelo A": 0.712, "Modelo B": 0.687}),
    "GSM8K (1319)":       (1319, {"Modelo A": 0.951, "Modelo B": 0.938}),
    "MMLU (14042)":       (14042, {"Modelo A": 0.884, "Modelo B": 0.871}),
}

for nombre, (n, modelos) in tabla.items():
    print(nombre)
    for m, p in modelos.items():
        print(f"  {m}: {p:.1%} ± {margen(p, n):.1%}")
    (a, pa), (b, pb) = modelos.items()
    dif = pa - pb
    m_dif = 1.96 * math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    veredicto = "real" if abs(dif) > m_dif else "cabe en el margen"
    print(f"  diferencia {dif:+.1%}, margen ±{m_dif:.1%}: {veredicto}")
```

Guárdalo como `margen.py` y córrelo:

```
# Windows
python margen.py

# macOS y Linux
python3 margen.py
```

1. Mira el margen de cada benchmark y compáralo con el número de preguntas.
2. Cambia los puntajes de GPQA para que la diferencia sea de 5 puntos y vuelve a correrlo.
3. Busca la tabla del anuncio de un modelo reciente, copia dos columnas y repite.

**Qué observar:** la misma diferencia de 1,3 puntos es ruido en GSM8K y señal en MMLU, y en GPQA Diamond ni siquiera 2,5 puntos alcanzan. El script usa la cuenta suelta, que es conservadora: con los resultados pregunta por pregunta, la cuenta pareada da márgenes más chicos, pero esos datos casi nunca se publican.

## Evaluar tu propia aplicación está en Aplicaciones con IA

Todo lo anterior sirve para elegir **candidatos**: qué tres o cuatro modelos vale la pena probar. La decisión final no la toma ningún benchmark público, porque ninguno tiene tus preguntas, tus documentos, tu idioma ni tu definición de una respuesta aceptable. Esa decisión se toma con un **conjunto dorado** propio, con métricas que separan los modos de fallar, con jueces calibrados contra tu equipo y con una compuerta que no deja pasar un cambio que empeora algo. Ese trabajo de producto está completo en [Evaluar una aplicación con IA](https://aaramirez.github.io/aplicaciones-con-ia/16-evaluar.html), del curso Aplicaciones con IA.

> **Un caso real.** **El líder de la tabla que no ganó la prueba.** Un equipo que armaba un asistente para clasificar reclamos escritos en español tenía que elegir modelo. La tabla pública ponía primero a un modelo grande que, además, encabezaba la arena. El equipo hizo lo que este capítulo propone: tomó los cinco primeros de la arena y dos modelos abiertos medianos, y los corrió sobre 400 reclamos reales ya clasificados por personas, con el mismo prompt para todos y tres corridas por modelo. El líder de la tabla quedó tercero, a 1,5 puntos del primero, una diferencia que cabía en el margen; un modelo abierto mediano empató con él en exactitud, costaba una fracción y respondía en la mitad del tiempo. Eligieron el mediano, y la tabla pública solo sirvió para armar la lista de candidatos.

> **En la práctica.** **Una ficha para leer cualquier tabla.** Antes de citar un resultado en un informe, anota en una línea: benchmark y número de preguntas, protocolo (ejemplos, cadena de pensamiento, herramientas, intentos), quién lo corrió, fecha, margen al 95 % y si el benchmark está saturado o es vivo. Si no puedes completar la línea, el número no está listo para decidir nada.

El capítulo siguiente usa estas herramientas para elegir: modelos abiertos o cerrados, de qué tamaño, con cuántos bits y a qué costo.

## La idea clave

Un número de benchmark es una estimación con margen, obtenida con un protocolo, sobre un examen que puede estar saturado o contaminado. Las arenas miden preferencia humana con preguntas nuevas, pero premian el estilo y también se pueden optimizar. Los modelos jueces escalan la evaluación y traen sesgos medibles de posición, longitud y autopreferencia. Todo eso sirve para elegir candidatos; la prueba que decide es la de tu caso.

## Pruébate

### Pruébate

- **¿Cuáles son las piezas de un benchmark y cuál casi nunca aparece en la tabla?**
  Respuesta: Un conjunto de preguntas, las respuestas esperadas (o pruebas que las verifican) y una métrica. El protocolo (plantilla, ejemplos, cadena de pensamiento, temperatura, extracción de la respuesta) casi nunca aparece y cambia mucho el número.
- **Un agente resuelve una tarea el 80 % de las veces. ¿Cuál es su pass^3?**
  Respuesta: 0,8³ ≈ 0,51: solo acierta las tres veces en la mitad de los casos.
- **¿En qué se diferencia la saturación de la contaminación?**
  Respuesta: La saturación es que los mejores modelos sacan puntajes tan altos que ya no se distinguen (y lo que falta son preguntas mal hechas). La contaminación es que las preguntas o respuestas estaban en los datos de entrenamiento, y el modelo puede acertarlas de memoria.
- **¿Por qué un benchmark vivo ayuda contra la contaminación?**
  Respuesta: Porque agrega preguntas nuevas con fecha y se puede mirar solo las publicadas después de la fecha de corte de los datos del modelo, que no pudo haberlas visto.
- **¿Qué significa que dos modelos de la arena tengan intervalos de confianza superpuestos?**
  Respuesta: Que con los votos disponibles no se puede afirmar que uno sea mejor que el otro: el orden entre ellos es, en buena parte, ruido.
- **¿Cómo se mide el sesgo de posición de un juez?**
  Respuesta: Presentándole los mismos pares dos veces con el orden invertido: si cambia de elección al cambiar el orden, tiene sesgo de posición, y ese par se cuenta como empate.

## Para investigar

### Para investigar

*Estas preguntas no se responden en el capítulo: búscalas por tu cuenta.*

1. ¿Qué es un intervalo de Wilson y por qué se prefiere a la fórmula √(p(1 − p)/n) cuando el puntaje está cerca de 0 % o de 100 %?
   Pista: busca «Wilson score interval».
2. ¿Cómo se calcula exactamente pass@k sin sesgo a partir de *n* muestras por problema, como propuso el artículo de HumanEval?
   Pista: busca «unbiased estimator pass@k Codex paper».
3. ¿Qué es MinHash y cómo se usa para encontrar copias casi idénticas de un benchmark dentro de un corpus de billones de tokens?
   Pista: busca «MinHash near-duplicate detection».
4. ¿Qué es la prueba de McNemar y para qué sirve al comparar dos clasificadores sobre las mismas preguntas?
   Pista: busca «McNemar test paired classifiers».
5. ¿Qué es la teoría de respuesta al ítem (*item response theory*) y cómo se usa para armar benchmarks más cortos que discriminan igual?
   Pista: busca «tinyBenchmarks IRT».

## Para saber más

### Para saber más

- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132) · el artículo de la arena y su método estadístico, en inglés
- [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) · cómo reportar márgenes de error en una evaluación, en inglés
- [A Careful Examination of LLM Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332) · el estudio de GSM1k sobre contaminación, en inglés
- [Benchmarking Hub de Epoch AI](https://epoch.ai/benchmarks) · resultados públicos con fecha y metodología, en inglés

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
