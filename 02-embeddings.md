---
titulo: "Embeddings y espacios semánticos"
curso: "Modelos de IA"
posicion: "Capítulo 02 de 10"
url: https://aaramirez.github.io/modelos-de-ia/02-embeddings.html
autor: "Alexander A. Ramírez M."
licencia: "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es)"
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
