---
titulo: "Atención y el Transformer"
curso: "Modelos de IA"
posicion: "Capítulo 03 de 10"
url: https://aaramirez.github.io/modelos-de-ia/03-atencion-y-transformer.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
