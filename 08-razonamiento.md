---
titulo: "Razonamiento: cadenas de pensamiento y modelos que piensan antes de responder"
curso: "Modelos de IA"
posicion: "Capítulo 08 de 10"
url: https://aaramirez.github.io/modelos-de-ia/08-razonamiento.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
