# Funcionamiento del grafo y nodos implementados

Este proyecto implementa un flujo **RAG (Retrieval-Augmented Generation)** utilizando **LangGraph**, donde el proceso de respuesta no es lineal, sino que se modela como un **grafo de estados**. Cada nodo del grafo recibe un estado compartido, realiza una operación concreta y devuelve el estado actualizado, permitiendo decisiones dinámicas durante la ejecución.

El objetivo principal es **controlar cuándo y cómo el modelo de lenguaje debe responder**, evitando alucinaciones y respuestas sin fundamento.

## Nodo retrieve

Este nodo se encarga de la **búsqueda semántica**. A partir de la pregunta del usuario, se genera un *embedding* y se consulta un índice vectorial FAISS para recuperar los fragmentos de texto más similares.

En este punto, los documentos recuperados solo son **candidatos** y aún no se consideran válidos para responder.

## Nodo judge

El nodo **judge** actúa como un **filtro inteligente de relevancia**. Recibe los fragmentos recuperados y utiliza un modelo de lenguaje para evaluar cuáles contienen información útil para responder a la pregunta original.

Este nodo devuelve:

- una lista de documentos aceptados (`kept`)
- una lista de razones (`reasons`) que justifican por qué cada fragmento es relevante

La salida está estructurada mediante **Pydantic**, lo que garantiza coherencia, trazabilidad y evita respuestas ambiguas del modelo. De este modo, el sistema no confía ciegamente en la similitud semántica, sino que aplica un **segundo nivel de validación**.

## Nodo route_next

Este nodo introduce **lógica de control del flujo** dentro del grafo. En función del resultado del juez:

- si no hay fragmentos relevantes, el grafo finaliza la ejecución
- si existe contexto válido, el flujo continúa hacia la generación de la respuesta

Gracias a este nodo, el sistema es capaz de **decidir no responder** cuando no dispone de información fiable, en lugar de inventar una respuesta.

## Nodo synthesize

El nodo **synthesize** es responsable de la **generación final de la respuesta**. Utiliza exclusivamente los fragmentos validados por el nodo *judge* y construye una respuesta basada únicamente en ese contexto.

Si el contexto no contiene la información necesaria, el sistema indica explícitamente que no dispone de datos suficientes. Esto refuerza el principio de **respuestas fundamentadas y controladas**.

## Valor añadido del enfoque con LangGraph

El uso de LangGraph permite separar claramente **búsqueda, evaluación, decisión y generación**, transformando un RAG tradicional en un sistema más robusto, explicable y alineado con buenas prácticas de **IA responsable**. El grafo facilita la extensión futura del flujo, por ejemplo, añadiendo nodos de re-búsqueda, verificación o feedback del usuario.
