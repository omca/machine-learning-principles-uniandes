# Etapa 2 — Clasificación de Hipertensión: Árbol de Decisión vs KNN

## Dataset

| Atributo | Detalle |
|---|---|
| Archivo | `Datos_hipertension.csv` |
| Registros | 1,990 |
| Columnas | 13 |
| Duplicados | 0 |
| Nulos | 0 |
| Split | 80% entrenamiento / 20% test (`random_state=77`) |

**Variables numéricas:** `Edad`, `Ingesta_Sal`, `Nivel_Stres`, `Colesterol`, `Duración_Sueño`, `BMI`, `Glucosa`

**Variables categóricas:** `Medicación`, `Historia_Familiar`, `Actividad_Fisica`, `Fumador`, `Enfermedad_Corazon`

**Variable objetivo:** `Hipertension` (clases: `Si` / `No`)

---

## Modelo 1 — Árbol de Decisión (`DecisionTreeClassifier`)

### Preprocesamiento
- Imputación con `SimpleImputer` (mediana para numéricas, moda para categóricas) dentro del pipeline
- Encoding de categóricas con `OneHotEncoder`
- Pipeline completo con `sklearn.pipeline.Pipeline`

### Búsqueda de hiperparámetros (GridSearchCV)
| Hiperparámetro | Valores explorados |
|---|---|
| `criterion` | `entropy`, `gini` |
| `max_depth` | `4, 6, 8, 10, 12` |
| `min_samples_split` | `3, 4, 5` |
| Validación cruzada | K-Fold (10 bloques) |

### Resultados obtenidos (test set)
> Nota: los resultados concretos de accuracy/precision/recall del árbol dependen de la ejecución del GridSearchCV. El modelo seleccionado es el de mayor accuracy en validación cruzada.

---

## Modelo 2 — K-Vecinos más Cercanos (`KNeighborsClassifier`)

### Preprocesamiento
- Encoding manual con `OneHotEncoder(drop="if_binary")` (variables binarias quedan en 1 columna)
- Escalado con `StandardScaler` — **obligatorio para KNN** ya que el algoritmo es sensible a la escala

### Selección de K
- Se usó `validation_curve` con `k = [1, 2, 3, 4, 5]` y CV=10
- Se seleccionó el K con mayor accuracy media en validación

### Resultados (test set)

```
              precision    recall  f1-score   support

          No       0.70      0.88      0.78       187
          Si       0.86      0.67      0.75       211

    accuracy                           0.77       398
   macro avg       0.78      0.77      0.77       398
weighted avg       0.79      0.77      0.76       398
```

#### Interpretación de métricas
- **Clase "No" (sin hipertensión):** recall de 0.88 — el modelo detecta bien a los sanos, pero con precision baja (0.70), lo que genera falsos positivos (sanos clasificados como enfermos).
- **Clase "Si" (con hipertensión):** precision de 0.86 — cuando dice "Si", acierta bien. Pero recall de 0.67 significa que deja escapar el 33% de casos reales de hipertensión (falsos negativos).

---

## Tabla comparativa

| Criterio | Árbol de Decisión | KNN |
|---|---|---|
| Accuracy (test) | ver ejecución | 0.77 |
| Interpretabilidad | Alta (árbol visualizable) | Baja (caja negra) |
| Escalado requerido | No | Sí (crítico) |
| Velocidad entrenamiento | Rápido | Rápido |
| Velocidad predicción | Muy rápida | Lenta (calcula distancias en tiempo real) |
| Manejo de nulos | Sí (imputer en pipeline) | No implementado |
| Búsqueda de hiperparámetros | GridSearchCV (exhaustiva) | validation_curve (manual) |
| Listo para producción | Sí (pipeline completo) | Parcialmente |

---

## Análisis técnico

### Ventajas
**Árbol de Decisión:**
- Pipeline completo: imputer + encoder + modelo en un solo objeto, seguro para producción
- GridSearchCV con 10-fold CV garantiza una selección robusta de hiperparámetros
- Modelo interpretable: se puede visualizar y explicar cada decisión

**KNN:**
- Implementación sencilla y sin supuestos sobre la distribución de los datos
- `drop="if_binary"` en el encoder es una optimización correcta (evita multicolinealidad en variables binarias)
- `validation_curve` permite visualizar el trade-off bias-varianza por K

### Desventajas
**Árbol de Decisión:**
- Propenso a sobreajuste si `max_depth` no se controla (aunque GridSearchCV lo mitiga)
- La imputación es innecesaria aquí (0 nulos en el dataset), aunque es buena práctica para producción

**KNN:**
- Lento en predicción: debe calcular distancias contra todos los registros de entrenamiento
- K explorado solo entre 1 y 5 — rango muy pequeño; valores mayores podrían mejorar la generalización
- Recall de 0.67 en clase "Si" es problemático en contexto médico: 1 de cada 3 enfermos no es detectado
- El preprocesamiento es manual (fuera de pipeline), lo que lo hace frágil en producción

---

## Análisis de negocio

En el contexto de **predicción de hipertensión**, el error más costoso es el **falso negativo** (paciente enfermo clasificado como sano), ya que implica no dar tratamiento a alguien que lo necesita.

| Modelo | Recall "Si" | Riesgo médico |
|---|---|---|
| KNN | 0.67 | Alto — 33% de enfermos no detectados |
| Árbol de Decisión | ver ejecución | Por determinar |

**Recomendación de negocio:** Para uso clínico se debe priorizar el **recall de la clase "Si"**. Un recall de 0.67 en KNN no es aceptable en un entorno de salud sin ajustar el umbral de decisión.

---

## Problemas identificados en el código

### Bug crítico — contaminación de datos entre modelos
Cuando ambos flags (`model_knn_nearest_neighbors = True` y `model_decision_tree = True`) se ejecutan juntos, el bloque KNN sobreescribe `x_train` con los datos ya escalados y encodeados (línea 77). El bloque del árbol de decisión recalcula `numeric_features` y `categorical_features` sobre ese `x_train` ya transformado, obteniendo features incorrectas.

**Solución:** Guardar `x_train` original antes de cualquier transformación y restaurarlo entre modelos, o usar siempre `Pipeline` para que las transformaciones sean internas.

### Redundancias
- `x_test.head()` (línea 135) no imprime nada, el resultado se descarta
- `p43 = confusion_matrix(y_test, y_pred)` (línea 245) se guarda pero nunca se usa; ya se visualiza con `ConfusionMatrixDisplay`
- El `SimpleImputer` en el árbol de decisión es innecesario para este dataset (0 nulos), aunque es válido por robustez

### Imports no utilizados
`LabelEncoder`, `RandomForestClassifier`, `GradientBoostingClassifier`, `LogisticRegression`, `SVC`, `SelectKBest`, `f_classif`, `seaborn`, `version` (de `importlib.metadata`)

---

## Qué se podría mejorar

1. **Unificar preprocesamiento de KNN en un Pipeline** — igual que el árbol, para que sea reproducible y seguro en producción
2. **Ampliar rango de K en KNN** — explorar `[1, 3, 5, 7, 9, 11, 15, 21]` para encontrar un K más robusto
3. **Ajustar umbral de decisión** en KNN para mejorar el recall de la clase "Si"
4. **Separar `x_train` original** con una variable inmutable (`x_train_original`) y derivar las versiones por modelo desde ahí
5. **Limpiar imports** — eliminar los que no se usan
6. **Agregar métricas adicionales** como `roc_auc_score` (ya importado pero no usado) para comparación más completa
7. **Agregar `random_state`** al `KNeighborsClassifier` para reproducibilidad en la `validation_curve`
