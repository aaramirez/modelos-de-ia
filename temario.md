---
titulo: "Tabla de contenido"
curso: "Modelos de IA"
url: https://aaramirez.github.io/modelos-de-ia/temario.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
