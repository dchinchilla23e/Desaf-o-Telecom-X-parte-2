# Telecom X - Predicción de Cancelación de Clientes

## 1. Introducción

### Objetivo del proyecto
El propósito de este análisis es identificar los factores asociados a la cancelación de clientes (`churn`) en Telecom X y construir modelos predictivos que permitan anticipar qué clientes tienen mayor probabilidad de abandonar el servicio.

### Problema de negocio
La pérdida de clientes representa un impacto directo sobre los ingresos, la estabilidad comercial y la sostenibilidad de la empresa. Por ello, resulta fundamental comprender qué variables explican la cancelación y qué perfiles de clientes presentan mayor riesgo de churn, con el fin de diseñar estrategias efectivas de retención.

### Objetivos analíticos
- Explorar y comprender la estructura del dataset.
- Realizar limpieza y preparación de los datos.
- Identificar patrones y variables relacionadas con la cancelación de clientes.
- Entrenar y evaluar modelos de clasificación para predecir churn.
- Proponer recomendaciones accionables desde la perspectiva del negocio.

---

## 2. Carga y comprensión de los datos

En esta etapa se realizó la carga del archivo `datos-telecom-x.csv` desde la ruta:

```python
/content/datos-telecom-x.csv
```

Posteriormente, se examinó la estructura general de los datos mediante funciones como:

- `head()`
- `info()`
- `describe()`
- análisis de valores nulos
- revisión de duplicados
- distribución de la variable objetivo

### Objetivos de esta etapa
- Identificar la variable objetivo `churn`.
- Clasificar las variables entre numéricas y categóricas.
- Detectar posibles problemas de calidad de datos.
- Verificar si existe desbalance entre clases.

### Hallazgos iniciales
- Se identificó correctamente la variable objetivo `churn`.
- El dataset contiene tanto variables categóricas como numéricas.
- Fue necesario revisar consistencia en nombres de columnas y formato de algunas variables.
- Se evaluó la distribución de los clientes que cancelaron frente a los que permanecieron.

---

## 3. Limpieza y preparación de datos

Con el fin de garantizar la calidad del análisis y del modelado, se realizaron las siguientes transformaciones:

### 3.1 Normalización de columnas
Se estandarizaron los nombres de las columnas para facilitar el trabajo en Python:
- conversión a minúsculas
- eliminación de espacios
- reemplazo de caracteres especiales

### 3.2 Tratamiento de la variable objetivo
La variable `churn` fue transformada a formato binario:
- `Yes` → `1`
- `No` → `0`

Esto permitió utilizarla directamente en modelos de clasificación supervisada.

### 3.3 Validación de registros
Se revisaron:
- valores faltantes
- duplicados
- consistencia de los tipos de datos

### 3.4 Separación de variables
Se definieron:
- `X`: variables predictoras
- `y`: variable objetivo (`churn`)

Además, se clasificaron las columnas en:
- variables numéricas
- variables categóricas

### 3.5 Partición en entrenamiento y prueba
Se realizó la división del dataset en conjuntos de entrenamiento y prueba mediante `train_test_split`, preservando la proporción de clases mediante `stratify=y`.

### 3.6 Transformación y balanceo
Para evitar fuga de información:
- el escalado se aplicó únicamente sobre el conjunto de entrenamiento en el pipeline correspondiente
- el sobremuestreo con **SMOTE** se aplicó solo sobre `X_train` y `y_train`

Esto garantiza una evaluación más realista del desempeño de los modelos.

---

## 4. Análisis exploratorio de datos (EDA)

El análisis exploratorio permitió identificar patrones relevantes asociados al churn.

### 4.1 Hallazgos principales
A partir de visualizaciones y análisis descriptivo, se observaron tendencias como las siguientes:

1. Los clientes con **contrato mensual** presentan una mayor probabilidad de cancelación que aquellos con contratos de uno o dos años.
2. Los clientes con menor **antigüedad (`tenure`)** muestran una mayor tendencia a abandonar el servicio.
3. Algunos métodos de pago, especialmente **Electronic Check**, presentan una mayor concentración de churn.
4. Los clientes con **cargos mensuales más altos** muestran mayor propensión a cancelar.
5. La contratación de ciertos servicios adicionales parece estar asociada a una mayor fidelización.
6. En muchos análisis de este dataset, los clientes con **internet por fibra óptica** suelen mostrar una mayor tasa de churn relativa.

### 4.2 Importancia del EDA
El análisis exploratorio no solo permitió comprender mejor el comportamiento de los clientes, sino también orientar la selección de variables relevantes para el modelado predictivo.

---

## 5. Modelado predictivo

Para resolver el problema de clasificación binaria se entrenaron dos modelos principales:

### 5.1 Regresión Logística
La **Regresión Logística** fue utilizada como modelo base por las siguientes razones:
- es interpretable
- funciona bien en problemas binarios
- permite establecer una línea base sólida para comparar modelos más complejos

### 5.2 Random Forest
El modelo **Random Forest** fue utilizado por su capacidad para:
- capturar relaciones no lineales
- modelar interacciones entre variables
- manejar bien datasets con variables de distinta naturaleza
- ofrecer medidas de importancia de variables

### 5.3 Flujo de entrenamiento
Cada modelo fue entrenado mediante pipelines que incluyeron:
- imputación de datos
- codificación de variables categóricas
- escalado cuando fue necesario
- aplicación de SMOTE sobre entrenamiento
- ajuste del modelo

---

## 6. Evaluación de modelos

La evaluación se realizó sobre el conjunto de prueba, utilizando métricas de clasificación:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-score**
- **ROC-AUC**

### 6.1 Importancia de las métricas
- **Recall** resulta especialmente importante cuando el objetivo es detectar la mayor cantidad posible de clientes con riesgo de cancelación.
- **Precision** permite medir qué tan confiables son las predicciones positivas.
- **F1-score** equilibra precisión y recall.
- **ROC-AUC** mide la capacidad general del modelo para discriminar entre clases.

### 6.2 Resultado general
Después de comparar los modelos, el mejor desempeño fue obtenido por:

**[Reemplazar aquí con el modelo ganador: Regresión Logística o Random Forest]**

Ejemplo de redacción si ganó Random Forest:
> Random Forest presentó el mejor desempeño general, al capturar patrones complejos y relaciones no lineales entre variables, mostrando una mejor capacidad predictiva frente a la Regresión Logística.

Ejemplo de redacción si ganó Regresión Logística:
> La Regresión Logística mostró un desempeño competitivo y más interpretable, constituyéndose como una opción robusta para la predicción del churn.

### 6.3 Espacio para métricas finales
Completar con los resultados obtenidos en el notebook:

- **Regresión Logística**
  - Accuracy: `[valor]`
  - Precision: `[valor]`
  - Recall: `[valor]`
  - F1-score: `[valor]`
  - ROC-AUC: `[valor]`

- **Random Forest**
  - Accuracy: `[valor]`
  - Precision: `[valor]`
  - Recall: `[valor]`
  - F1-score: `[valor]`
  - ROC-AUC: `[valor]`

---

## 7. Variables más influyentes

En el caso de Random Forest, se analizó la importancia de variables para identificar cuáles características aportan más a la predicción del churn.

### Interpretación de esta sección
El análisis de importancia de variables permite traducir los resultados del modelo en decisiones de negocio. Es decir, ayuda a entender qué factores deben monitorearse y sobre cuáles conviene enfocar las estrategias de retención.

### Ejemplos de variables que suelen ser relevantes en este tipo de problema
- tipo de contrato
- antigüedad del cliente (`tenure`)
- cargos mensuales
- servicio de internet
- método de pago
- servicios adicionales contratados

### Espacio para resultados
Agregar aquí el listado o gráfico con las variables más importantes obtenido en el notebook.

---

## 8. Comparación e interpretación final

La comparación entre modelos permite determinar cuál es más adecuado según el objetivo del negocio.

### Interpretación orientada al churn
En este problema, no basta con predecir correctamente la clase mayoritaria. Lo más importante es identificar correctamente a los clientes con probabilidad de cancelación.

Por ello:
- si la prioridad es detectar la mayor cantidad posible de clientes en riesgo, se debe priorizar **Recall**
- si se busca equilibrio entre precisión y detección, es preferible revisar **F1-score**
- si se desea evaluar discriminación global, se debe observar **ROC-AUC**

### Modelo recomendado
**[Reemplazar con el modelo ganador]**

Justificación sugerida:
> El modelo seleccionado ofrece el mejor balance entre capacidad predictiva e interpretación de resultados, por lo que se considera la mejor alternativa para apoyar decisiones de retención de clientes en Telecom X.

---

## 9. Conclusiones

El análisis desarrollado permitió identificar factores relevantes asociados a la cancelación de clientes en Telecom X.

### Conclusiones principales
1. Existen variables con una relación clara con el churn, especialmente el tipo de contrato, la antigüedad del cliente, los cargos mensuales y ciertos servicios contratados.
2. Los clientes con menor permanencia y contratos mensuales presentan mayor riesgo de cancelación.
3. El modelado predictivo permite anticipar qué clientes tienen una mayor probabilidad de abandonar la empresa.
4. El modelo **[Reemplazar con el nombre del mejor modelo]** mostró el mejor desempeño para este problema.
5. Los resultados obtenidos permiten pasar de un análisis descriptivo a una estrategia preventiva y accionable de retención.

---

## 10. Recomendaciones de negocio

A partir del análisis y de los modelos construidos, se proponen las siguientes recomendaciones:

1. **Diseñar campañas de retención temprana** para clientes nuevos o con baja antigüedad.
2. **Promover contratos de mayor duración**, ya que los contratos mensuales muestran mayor propensión al churn.
3. **Monitorear clientes con cargos mensuales altos**, puesto que pueden presentar mayor riesgo de cancelación.
4. **Revisar la experiencia de clientes con ciertos servicios o métodos de pago** que se asocian con mayor churn.
5. **Integrar el modelo predictivo en procesos de seguimiento comercial**, para anticipar la cancelación y priorizar acciones preventivas.
6. **Segmentar clientes por nivel de riesgo**, permitiendo campañas más precisas y eficientes.

---

## 11. Posibles mejoras futuras

Como líneas de trabajo futuras, se recomienda:

- realizar ajuste de hiperparámetros con `GridSearchCV` o `RandomizedSearchCV`
- evaluar modelos adicionales como XGBoost o LightGBM
- calibrar probabilidades de predicción
- incorporar explicabilidad mediante SHAP
- desplegar el modelo en una aplicación de monitoreo con Streamlit
- construir un tablero de seguimiento para churn y retención

---

## 12. Cierre

Este proyecto demuestra cómo el análisis de datos y el aprendizaje automático pueden contribuir directamente a resolver un problema de negocio real. La predicción del churn no solo permite comprender mejor el comportamiento del cliente, sino también intervenir de forma anticipada para mejorar la permanencia y la rentabilidad de la empresa.

---

