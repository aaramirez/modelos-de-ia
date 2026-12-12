---
titulo: "Modelos multimodales e imágenes: los modelos de difusión"
curso: "Modelos de IA"
posicion: "Capítulo 07 de 10"
url: https://aaramirez.github.io/modelos-de-ia/07-multimodales-y-difusion.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
