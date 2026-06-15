# Clasificación de Usuarios de Telefonía Móvil (Smart vs. Ultra)

## Descripción del Proyecto
Este proyecto de *machine learning* tiene como objetivo desarrollar un modelo de clasificación binaria capaz de analizar el comportamiento mensual de los clientes de una compañía de telecomunicaciones (Megaline) y recomendar el plan más adecuado: **Smart** o **Ultra**. 

Dado que los datos ya han sido preprocesados en etapas anteriores, el enfoque central de este repositorio es la construcción, evaluación y optimización de modelos predictivos que superen la probabilidad básica de acierto.

## Tecnologías Utilizadas
* **Lenguaje:** Python 3
* **Manipulación de datos:** Pandas
* **Machine Learning:** Scikit-Learn (`DecisionTreeClassifier`, `RandomForestClassifier`, `LogisticRegression`)

## Diccionario de Datos
El dataset (`users_behavior.csv`) contiene el comportamiento mensual de los usuarios con las siguientes características:
* `calls`: Número de llamadas realizadas.
* `minutes`: Duración total de las llamadas en minutos.
* `messages`: Número de mensajes de texto enviados.
* `mb_used`: Tráfico de internet utilizado en megabytes.
* `is_ultra`: Etiqueta objetivo (1 para plan Ultra, 0 para plan Smart).

## Metodología
1. **Segmentación de Datos:** Al contar con un único archivo fuente, el dataset se dividió utilizando una proporción estándar **3:1:1** (60% entrenamiento, 20% validación, 20% prueba) para garantizar una evaluación rigurosa del modelo final sin incurrir en fuga de datos (*data leakage*).
2. **Búsqueda de Hiperparámetros:** Se entrenaron y ajustaron tres arquitecturas diferentes iterando a través de sus hiperparámetros:
   * Árbol de Decisión (variando `max_depth`).
   * Bosque Aleatorio (variando `n_estimators` y `max_depth`).
   * Regresión Logística.
3. **Métrica de Evaluación:** La métrica principal utilizada para evaluar el rendimiento de los modelos fue la Exactitud (`accuracy_score`).

## Resultados y Conclusiones
* **Modelo Ganador:** El **Bosque Aleatorio** demostró el mejor rendimiento en la fase de validación, capturando las relaciones complejas del comportamiento de los usuarios de manera más efectiva que el modelo lineal y evitando el sobreajuste del árbol individual.
* **Evaluación Final:** Al ser sometido al conjunto de prueba (datos no vistos), el modelo superó el umbral requerido para su despliegue.
* **Prueba de Cordura (*Sanity Check*):** Se demostró la viabilidad del modelo comparándolo con un clasificador base (estrategia de clase mayoritaria). El modelo entrenado superó con éxito la prueba, demostrando el reconocimiento de patrones matemáticos reales por encima del desbalance natural de las clases.
