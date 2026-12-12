---
titulo: "Del texto a los números: tokenización"
curso: "Modelos de IA"
posicion: "Capítulo 01 de 10"
url: https://aaramirez.github.io/modelos-de-ia/01-tokenizacion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
