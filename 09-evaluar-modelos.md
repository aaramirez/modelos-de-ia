---
titulo: "Evaluar modelos: benchmarks, contaminación, personas y jueces"
curso: "Modelos de IA"
posicion: "Capítulo 09 de 10"
url: https://aaramirez.github.io/modelos-de-ia/09-evaluar-modelos.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
