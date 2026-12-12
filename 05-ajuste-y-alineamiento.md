---
titulo: "Ajuste fino, instrucciones, RLHF y DPO"
curso: "Modelos de IA"
posicion: "Capítulo 05 de 10"
url: https://aaramirez.github.io/modelos-de-ia/05-ajuste-y-alineamiento.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
