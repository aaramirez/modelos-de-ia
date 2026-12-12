---
titulo: "Generar: temperatura, top-p y muestreo"
curso: "Modelos de IA"
posicion: "Capítulo 06 de 10"
url: https://aaramirez.github.io/modelos-de-ia/06-generar.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
