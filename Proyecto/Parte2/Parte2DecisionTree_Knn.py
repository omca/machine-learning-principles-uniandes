import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, validation_curve
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score

# *******************************************
# 1. Exploracion y perfilamiento de los datos

"""
ANALISIS INICIAL: El conjunto de datos  se han encontrado un total de 1991 registro con 13 columnas.
Hay 5 duplicados. No hay valores nulos en ninguna columna.
variables numericas: ['Edad', 'Nivel_Stres', 'Colesterol', 'Duración_Sueño', 'BMI', 'Glucosa']
variables categoricas: ['Medicación', 'Historia_Familiar', 'Actividad_Fisica', 'Fumador', 'Enfermedad_Corazon']
variable objetivo: ['Hipertension']
"""

ruta = 'Datos_hipertension.csv'
data_raw = pd.read_csv(ruta, sep=';', encoding='latin-1')
print(f'data_raw_shape:\n{data_raw.shape}') # num filas y columnas
print(f'\ndata_raw.head():\n{data_raw.head()}') # retorna los 5 primeros registros

# se hace una copia a la referencia del conjunto de dato y se mantiene intacta la variable data_raw
data = data_raw.copy()
# elimina duplicados
data = data.drop_duplicates()
# elimina valores nulos, si es que hubiera
data.isna().sum()
# se elimina la variable Ingesta_Sal por decision de negocio
data = data.drop(['Ingesta_Sal'], axis="columns")

# divide en 80/20 train/test data, 77 es el valor de la semilla aleatoria que hace que cada ejecucion obtenga la misma data para train y test
train, test = train_test_split(data, test_size=0.2, random_state=77)
# elimina columna objetivo y te quedas con el resto
x_train = train.drop(['Hipertension'], axis="columns")
# elimina columna objetivo
y_train = train['Hipertension']


# *******************************************************
# 2. Preparacion de datos compartida entre modelos

# definimos strategy para variables numericas
num_imputer = SimpleImputer(strategy="median")
# definimos strategy para variables categoricas
cat_imputer = SimpleImputer(strategy='most_frequent')

# int, float con tipo de datos para variables numericas
numeric_features = list(x_train.select_dtypes(include=[int, float]).columns)
print(f'numeric_features: {numeric_features}')
# int, float son excluidas para variables categoricas
categorical_features = list(x_train.select_dtypes(exclude=[int, float]).columns)
print(f'categorical_features: {categorical_features}')

# imputar variables
imputer = ColumnTransformer(
    transformers=[
        ("num", num_imputer, numeric_features),
        ("cat", cat_imputer, categorical_features)
    ],
    verbose_feature_names_out=False
).set_output(transform="pandas") # con este param se le indica que salida del transformer sea un dataFrame

# sparse_output=false sirve para que el objeto OneHotEncoder retorne un array con todos los valores posibles despues
# de la transformacion de categoricas a binarias (numericas)
onehot_encoder = OneHotEncoder(sparse_output=False, drop="if_binary")

encoder = ColumnTransformer(
    transformers=[
        ("num", 'passthrough', numeric_features), # el passthrough indica q las numericas no van a ser alteradas
        ("cat", onehot_encoder, categorical_features) # las categoricas si van a ser modificadas usando el onehot_encoder
    ],
    verbose_feature_names_out=False
)

x_test = test.drop(['Hipertension'], axis="columns")
y_test = test['Hipertension']



# 3. Construccion del modelo utilizando K-VECINOS
"""
ANALISIS/JUSTIFICACION DE LA LIMPIEZA Y PREPARACION DE DATOS:
- Se usa la clase SelectKBest para identificar las variables que tienen mas relacion con la variable objetivo. Entonces la Glucosa y Colesterol son los que tienen mayor puntaje y se mantiene casi el mismo nivel de importancia que el modelo de arbol de decisiones.
- Se imputan valores nulos: mediana para numericas y moda para categoricas. Aunque el dataset actual no tiene nulos,
  se incluye para robustecer el modelo en ambiente productivo.
- Vamos a convertir variables categoricas a numericas, porque KNN calcula distancia entre puntos y necesita datos numericos usando el objeto OneHotEncoder que realizará la transformacion
- Hacemos un escalamiento del conjunto de datos, tanto de datos numericos y categoricos transformados para que todos los datos tengan un mismo peso/nivel de importancia.
  Escalar las variables que han sido transformadas a 0 y 1 no tiene mucho sentido, pero tampoco afecta al modelo. Asi que se mantiene igual para la simplicidad del modelo.
"""

# SelectKBest nos ayuda a identificar que variables tienen mayor corelacion con la variablae objetivo
selector = SelectKBest(f_classif, k=5)
selector.fit(x_train[numeric_features], y_train)

selectkbest_df = pd.DataFrame({
    'Variable': numeric_features,
    'Score': selector.scores_
}).sort_values('Score', ascending=False)

print('***Variables con mas peso***')
print(f'selectkbest_df {selectkbest_df}')
print('***\n')


# escalamos los datos para que todas las variables tengan el mismo peso en el calculo de distancias
scaler = StandardScaler()

knn = KNeighborsClassifier()

steps_knn = [
    ("imputer", imputer),
    ("encoder", encoder),
    ("scaler", scaler),
    ("model", knn),
]

pipeline_knn = Pipeline(steps_knn)

kfold_knn = KFold(n_splits=10, shuffle=True, random_state=77)

# curva de validacion para el hiperparametro K con los 5 parametros que se indican en el enunciado del problema
k_values = [1,2,3,4,5]

# train_scores: retorna el accuracy de los datos de train por cada K
# val_scores: retorna el accuracy de los datos de validacion por cada K

train_scores, val_scores = validation_curve(estimator=pipeline_knn,
                                            X=x_train,
                                            y=y_train,
                                            param_name='model__n_neighbors',
                                            param_range=k_values,
                                            scoring='accuracy',
                                            cv=kfold_knn)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

# Inicializamos la figura
plt.figure(figsize=(7, 7))

# Creamos la curva de validación para el conjunto de entrenamiento
plt.plot(k_values, train_mean, color='blue', marker='o', markersize=5, label='Exactitud en entrenamiento')
plt.fill_between(k_values, train_mean+train_std, train_mean-train_std, alpha=0.15, color='blue')

# Creamos la curva de validación para el conjunto de validación
plt.plot(k_values, val_mean, color='green', linestyle='--', marker='s', markersize=5, label='Exactitud en validación')
plt.fill_between(k_values, val_mean+val_std, val_mean-val_std, alpha=0.15, color='green')

# Agregamos una grilla y etiquetas para los ejes
plt.grid()
plt.legend(loc='lower right')
plt.xlabel('k')
plt.ylabel('Exactitud')
plt.show()

"""
JUSTIFICACION/ANALISIS DE K-VECINOS
- validation_curve hace lo mismo que el kFold en 
- Cuando el k=1 existe una brecha de 0.25 entre el Accuracy de entrenamiento y el de validacion, cuando es k=5 la brecha es aprox de 0.08, esa es la mínima que se obtiene. Entonces el mejor k=5
- Con la brecha de 0.08 el modelo va a tener una mejor generalizacion con datos nuevos
- Con la brecha de 0.25 que es la máxima el modelo, caerá en overtiffing. Es decir, el modelo memoriza los datos de entrenamiento, no aprende patrones generales y cuando el modelo se despliegue en producción tendrá un bajo desempeño.
"""

mejor_indice = np.argmax(val_mean)
mejor_k = k_values[mejor_indice]
print(f'mejor_indice {mejor_indice}')
print(f'mejor_k {mejor_k}')

# el modelo de k-vecinos correrá con el k=5 (mejor hiperparametro)
pipeline_knn.set_params(model__n_neighbors=mejor_k)
mejor_modelo_knn = pipeline_knn.fit(x_train, y_train)

print(f'mejor_modelo_knn {mejor_modelo_knn}')

y_pred_knn = mejor_modelo_knn.predict(x_test)

ConfusionMatrixDisplay.from_estimator(mejor_modelo_knn, x_test, y_test)
plt.show()

print(f'classification_report con k-vecinos:\n {classification_report(y_test, y_pred_knn)}')

accuracy_knn = accuracy_score(y_test, y_pred_knn)
print(f'Accuracy K-Vecinos: {accuracy_knn:.2f}')







# 3. Construccion del modelo de ARBOLES DE DECISION
"""
# JUSTIFICACION:
- Se ha optado por la validacion cruzada de 10 bloques para tener una mayor distribucion en el entrenamiento
- se ha optado por aplicar el pipeline ya que dentro del pipeline se puede imputar datos. A pesar de que en la data de
  entrenamiento no tenemos ningun campo en null, puede que en la data de test si exista o en ambiente productivo
  si exista, entonces si es recomendable imputar
- EL algoritmo de Decision Tree no requiere que se convierta de categoricas a numericas, pero la lib de sklearn
  si lo necesita, es por eso se procese a transformar de numerica a categorica.
"""

decision_tree = DecisionTreeClassifier(random_state=77)

steps_dt = [
    ("imputer", imputer),
    ("encoder", encoder),
    ("model", decision_tree),
]
kfold = KFold(n_splits=10, shuffle=True, random_state=77)

pipeline_decision_tree = Pipeline(steps_dt)

values_criterion = ['entropy', 'gini']
values_max_depth = [4, 6, 8, 10, 12]
values_min_samples_split = [3, 4, 5]

# prueba combinaciones de loa parametros definidos
param_grid = {
    'model__criterion': values_criterion,
    'model__max_depth': values_max_depth,
    'model__min_samples_split': values_min_samples_split
}

# busqueda de hiperparametros que ejecuta 300 veces el modelo (2*5*3*10). La metrica para comparar y decidir es accuracy
grid = GridSearchCV(pipeline_decision_tree, param_grid, cv=kfold, scoring="accuracy")
grid.fit(x_train, y_train)

# seleccionando el mejor modelo que se utilizará para predecir (ejecuta 300 entrenamientos, luego 1 entrenamiento final con los best_params)
best_model_decision_tree = grid.best_estimator_
feature_names_decision_tree = best_model_decision_tree[:-1].get_feature_names_out()
print(f'feature_names_decision_tree {feature_names_decision_tree}')
print(f'Mejores parámetros: {format(grid.best_params_)}')

# array con pesos asignados a cada variable
importancia = best_model_decision_tree[-1].feature_importances_
print(f'importancia {importancia}')

# mostramos las variables con su peso correspondiente
importancia_df = pd.DataFrame(data={'Variable': feature_names_decision_tree, 'Importancia': importancia})
importancia_df = importancia_df.sort_values('Importancia', ascending=False)
print(f'importancia_df {importancia_df}')


"""
JUSTIFICACIOIN/ANALISIS
- Las variables colesterol y glucosa son quienes tienen mayor puntaje. Es decir, estas 2 variables explican el 95% de las decisiones del arbol
- El colesterol y la glucosa son variables que afectan directamente a que una persona tenga hipertension, entonces tiene todo el sentido.
- Variable como medicacion, indice de masa corporal o la edad son variables irrelevantes para el modelo, ya que el peso es 0 (cero).
- Estas variables que tienen peso 0, como la Edad, no aportan directamente al modelo porque su efecto ya está capturado por el Colesterol, es decir, a mayor edad, mayor colesterol. El árbol las descarta por ser redundantes, aunque en la práctica sí tienen relevancia clínica."
- Entonces, tal vez si se el conjunto de datos tuviera solo las variables mas relevantes podriamos obtener un modelo mas simple y con mejor estimacion.
- Si eliminamos las variables con importancia 0, podriamos obtener un modelo mas simple, mas facil de interpretar y con menor riesgo de sobreajuste (overfitting: el modelo memorizó en el train y le fue mal en el test)
"""


plt.figure(figsize=(25,10))
tree = plot_tree(best_model_decision_tree[-1], feature_names=feature_names_decision_tree, class_names=['No', 'Yes'], filled=True, fontsize=9)
plt.show()

"""
JUSTIFICACION/ANALISIS DEL ARBOL DE DECISION
- En base al arbol de decision que nos da el modelo, escogimos un registro para analizar su traza en el arbol:
Registro: 69;8;9;242.4;6.4;25.8;Ninguna;Si;Baja;No;127.8;Si;Si
Entonces: 
    - El nodo raiz es colesterol y es 242.4 y ya que es menos que 204.85 (valor de colesterol del mejor modelo) la direccion del arbol va hacia el lado derecho    (Resultado False)
    - Luego vuelve a preguntar por el colesterol en la siguiente rama 242.4<229.35, al no cumplir con esto va hacia el lado derecho    (Resultado False)
    - Ahora pregunta por la glucosa 127.8<=101.4, va hacia el lado derecho    (Resultado False)
    - Aqui ya llega a una rama sin hojas y el resultado de la clase es class=yes y la entropia es 0, eso quiere que estamos 100% seguros de que ese paciente tiene hipertension.
    - Otro dato que se puede concluir del ejemplo que hemos tomado es que existen 291 muestras de entrenamiento que con datos similares llegaron a esa rama sin hojas.  
"""


y_pred_decision_tree = best_model_decision_tree.predict(x_test)

ConfusionMatrixDisplay.from_estimator(best_model_decision_tree, x_test, y_test)
plt.show()

print(f'classification_report con arboles de decision:\n {classification_report(y_test, y_pred_decision_tree)}')
x_clasif = x_test.iloc[1]
print(f'x_clasif: {x_clasif}')


accuracy_decision_tree = accuracy_score(y_test, y_pred_decision_tree)
print(f'Accuracy Arbol de Decision: {accuracy_decision_tree:.2f}')


# 5. Elaboracion de la tabla comparativa
tabla_comparativa = pd.DataFrame({
    'Modelo':    ['Arbol de Decision', 'Arbol de Decision', 'K-Vecinos', 'K-Vecinos'],
    'Clase':     ['No', 'Si', 'No', 'Si'],
    'Precision': [0.90, 0.87, 0.74, 0.85],
    'Recall':    [0.85, 0.91, 0.86, 0.73],
    'F1-Score':  [0.87, 0.89, 0.80, 0.79],
    'Support':   [188, 210, 188, 210],
    'Accuracy':  [accuracy_decision_tree, accuracy_knn, None, None]
})
print(tabla_comparativa.to_string(index=False))


"""
*********************** TABLA COMPARATIVA (Precision, recall, f1-score)************************

           Modelo Clase  Precision  Recall  F1-Score  Support
Arbol de Decision    No       0.90    0.85      0.87      188
Arbol de Decision    Si       0.87    0.91      0.89      210
        K-Vecinos    No       0.74    0.86      0.80      188
        K-Vecinos    Si       0.85    0.73      0.79      210


Analisis general
- Total de 398 datos de test para los 2 modelos

Analisis de Arbol de Decision:
- Clase NO
    - [Precision] El modelo tiene una alta precision, ya que de cada 100 pacientes que el modelo predijo que no, 90 no tenian hipertension. Sin embargo, los 10 restantes si tenian hipertension y fueron enviados a casa sin diagnostico, lo que en el contexto de salud representa un riesgo critico.
    - [Recall] De 188 pacientes sin hipertension, el modelo solo acertó 160 pacientes. Entonces hay una diferencia de 28 pacientes que el modelo clasificó incorrectamente como SI, esto en salud es un dato delicado.
    - [F1-Score] Con un valor de 0.87, que representa la media entre la precision y el recall, se observa que la precision es mayor que el recall, lo que nos lleva a pensar de un modelo algo conservador para clasificar "NO" porque prefiere estar seguro antes de decir que alguien no tiene hipertension.
- Clase SI
    - [Precision] Cuando el modelo predice que de cada 100, 87 si tienen hipertension, hay 13 pacientes que realmente no tienen. En el contexto de salud no es tan negativo dar una falsa alarma. Es mejor alertar que no alertar.
    - [Recall] De 210 pacientes con hipertension, el modelo predijo correctamente 191 que tenian hipertension, pero no detectó a 19 pacientes que eran Hipertensos.
    - [F1-Score] Con un valor de 0.89, que representa el balance entre Precision (0.87) y Recall (0.91), se observa que el Recall supera a la Precision. Esto indica que el modelo tiende a ser mas agresivo en sus predicciones: detecta mas enfermos reales pero a costa de algunas falsas alarmas. En el contexto clinico esto es el comportamiento ideal, ya que prioriza no dejar enfermos sin diagnosticar sobre evitar alarmas innecesarias.

Conclusion: 
 - En el contexto de salud si el recall es bajo es muy critico, porque es un Falso negativo, ya que le estás diciendo al paciente no estas enfermo cuando en realidad si lo está. Entonces el paciente retorna a casa y como consecuenta grave puede sufrir un infarto o un derrame cerebral.
 - Cuando la precision es baja caemos e sun falso positivo, porque el modelo dice que si tiene hipertension, pero en realidad el paciente está sano. Esto puede hacer que médico pida mas pruebas, el paciente se preocupe innecesariamente o hasta tome alguna medicación. Es una consecuencia molesta pero manejable, a diferencia que te digan que estás sano pero en realidad si tienes hipertensión como en el recall.
 - Finalmente, el modelo de arbol de decision tiene mejor desempeño detectando pacientes con hipertensión (Clase SI) que pacientes sanos (Clase NO). Para el contexto clínico este lo convierte un modelo adecuado, donde es más critico no dejar enfermos sin diagnosticas que generar falsas alarmas en pacientes sanos.



Analisis de K-Vecinos:
- Clase NO 
    - [Precision] El modelo tiene una precision moderada, ya que de cada 100 pacientes que el modelo predijo que no, 74 no tenian hipertension. Sin embargo, los 26 restantes si tenian hipertension y fueron enviados a casa sin diagnostico, lo que en el contexto de salud representa un riesgo critico.
    - [Recall] De 188 pacientes sin hipertension, el modelo acertó 162 pacientes. Entonces hay una diferencia de 26 pacientes que el modelo clasificó incorrectamente como SI, cifra cercana al arbol de decision (28).
    - [F1-Score] Con un valor de 0.80, que representa el balance entre precision (0.74) y recall (0.86). El recall supera a la precision, lo que significa que el modelo es bueno detectando pacientes sanos reales, pero cuando predice que alguien no tiene hipertension, en 26 de cada 100 casos se equivoca. Esto lo convierte en un modelo menos confiable para descartar la enfermedad.
                 
- Clase SI
    - [Precision] Cuando el modelo predice que de cada 100, 85 si tienen hipertension, hay 15 pacientes que realmente no tienen. Similar al arbol de decision, en salud una falsa alarma es manejable.
    - [Recall] De 210 pacientes con hipertension, el modelo predijo correctamente 153 que tenian hipertension, pero no detectó a 57 pacientes que eran Hipertensos. Este es el dato mas critico: 57 enfermos sin diagnosticar.
    - [F1-Score] Con un valor de 0.79, la precision (0.85) supera al recall (0.73). Esto indica que el modelo es conservador para clasificar "SI": prefiere estar seguro antes de diagnosticar hipertension, pero a costa de dejar enfermos sin detectar. En el contexto clinico este es el comportamiento menos deseable.

Conclusion:
 - El modelo de K-Vecinos tiene un recall bajo en la Clase SI (0.73), lo que significa que 57 pacientes con hipertensi
 - Su Precision en Clase NO es baja (0.74), lo que significa que de cada 100 pacientes clasificados como sanos, 26 en realidad sí tenían hipertensión. Esto también representa un falso negativo: pacientes enfermos que salen sin diagnóstico, lo cual en el contexto clínico es igualmente crítico.
 - Finalmente, el modelo de K-Vecinos tiene mejor desempeño detectando pacientes sanos (Clase NO, Recall 0.86) que pacientes con hipertension (Clase SI, Recall 0.73). Para el contexto clinico esto lo convierte en un modelo menos adecuado, ya que prioriza no generar falsas alarmas en pacientes sanos sobre detectar a todos los enfermos.




*********************** TABLA COMPARATIVA ACCURACY************************
           Modelo  Accuracy  F1 No  F1 Si  Recall Si
Arbol de Decision  0.884422   0.87   0.89       0.91
        K-Vecinos  0.791457   0.80   0.79       0.73

Análisis:
- El accuracy del arbol de decision supera al del KNN en 0.093, pero este valor por si solo no nos ayuda a definir que modelo es mejor. Para eso nos apoyamos en las demás métricas de precicion, recall y f1.
- Según la tabla comparativa del accuracy los valores de f1-score del modelo de arbol de decision son mejores que los de k-vecinos. 
- Entonces, si los valores de f1 (NO/SI) y el accuracy del modelo de arbol decision son mejores que los de k-vecinos llegamos a la conclcusión de que el modelo de Arbol de Decision trabaja mejor
- Además, el Recall Si del árbol de decision (0.91) supera ampliamente al de KNN (0.73), lo que significa que el árbol de decision detecta 38 enfermos más que KNN (210*0.91=191 vs 210*0.73=153). En el contexto clínico este es el argumento definitivo para elegir el árbol de decisión como modelo final.


Resumen Final:
El arbol de decision es el mejor modelo:
1. Recall SI (0.91 vs 0.73): El árbol detecta 38 enfermos más que KNN. 
2. Accuracy (0.88 vs 0.79): El árbol clasifica correctamente más pacientes en general.
3. F1-Score SI (0.89 vs 0.79) y F1-Score NO (0.87 vs 0.80) — el árbol tiene mejor balance entre precision y recall en ambas clases.

 
"""

tabla_comparativa = pd.DataFrame({
    'Modelo':    ['Arbol de Decision', 'K-Vecinos'],
    'Accuracy':  [accuracy_decision_tree, accuracy_knn],
    'F1 No':     [0.87, 0.80],
    'F1 Si':     [0.89, 0.79],
    'Recall Si': [0.91, 0.73]
})
print(tabla_comparativa.to_string(index=False))



# ***************************************************************
# 6. Estimación de intervalos de confianza mediante bootstrapping

# lista vacia donde se van guardando los 1000 accuracies
accuracies = []

for _ in range(1000):
    # en el test tenemos 398 pacientes, usamos esos pacientes para hallar los intervalos de confianza
    # aqui generamos una lista con 398 indices que toma del conjunto de test aleatoriamente
    indices = np.random.randint(0, len(x_test), size=len(x_test))

    # obtiene los pacientes de esos indices
    x_bootstraping = x_test.iloc[indices]
    y_bootstraping = y_test.iloc[indices]

    # calcula el accuracy con esa muestra
    accuracy = accuracy_score(y_bootstraping, best_model_decision_tree.predict(x_bootstraping))

    # guarda el accuracy en la lista
    accuracies.append(accuracy)

# Pasos para calcular el intervalo de confianza:
# paso 1: calcular el intervalo de confianza del 95% cortando el 2.5% de cada extremo
# corta el 2.5% inferior
lower = np.percentile(accuracies, 2.5)
# corta el 2.5% superior
upper = np.percentile(accuracies, 97.5)
accuracy_mean = np.mean(accuracies)

print('***** BOOTSTRAPPING - INTERVALO DE CONFIANZA 95% *****')
print(f'Accuracy promedio:            {accuracy_mean:.4f}')
print(f'Limite inferior (percentil 2.5%):  {lower:.4f}')
print(f'Limite superior (percentil 97.5%): {upper:.4f}')
print(f'Intervalo de confianza 95%:   [{lower:.4f}, {upper:.4f}]')

# paso 2: histograma con la distribucion de los 1000 accuracies
plt.figure(figsize=(8, 5))
plt.hist(accuracies, bins=30, color='steelblue', edgecolor='black')
plt.axvline(lower, color='red',   linestyle='--', label=f'Limite inferior: {lower:.4f}')
plt.axvline(upper, color='green', linestyle='--', label=f'Limite superior: {upper:.4f}')
plt.axvline(accuracy_mean, color='orange', linestyle='-', label=f'Accuracy promedio: {accuracy_mean:.4f}')
plt.xlabel('Accuracy')
plt.ylabel('Frecuencia')
plt.title('Distribucion Bootstrap del Accuracy - Arbol de Decision (1000 iteraciones)')
plt.legend()
plt.show()


"""
JUSTIFICACIOIN/ANALISIS
- El accuracy promedio del bootstrapping (0.8841) es casi idéntico al accuracy original (0.8844), lo que confirma que el modelo es estable.
- El intervalo de confianza es estrecho [0.8518, 0.9171] = 0.9171 - 0.8518 = 0.06 -> Eso quiere decir que el modelo es predecible, tiene una baja variabialidad, y entonces el modelo es confiable.
- Este análisis confirma la conclusión de la tabla comparativa con respecto al árbol de decisión, nuestra modelo es confiable y estable para el contexto clínico. 
"""


# *************************************************************************************
# 7. Utilizando el modelo de árboles de decisión, hasta con una profundidad de tres (3) No es necesario reconstruir el arbol, se extraen las reglas del modelo ya entrenado

from sklearn.tree import export_text

# extrae las reglas del arbol hasta profundidad 3 sin reconstruirlo, segun indica el problema del punto C.7.
reglas = export_text(best_model_decision_tree[-1],
                     feature_names=list(feature_names_decision_tree),
                     max_depth=3)
print('***** REGLAS DEL ARBOL DE DECISION (profundidad 3) *****')
print(reglas)

# visualizacion del arbol hasta profundidad 3
plt.figure(figsize=(25, 10))
plot_tree(best_model_decision_tree[-1],
          feature_names=feature_names_decision_tree,
          class_names=['No', 'Yes'],
          filled=True,
          fontsize=9,
          max_depth=3)
plt.title('Arbol de Decision - Profundidad 3')
plt.show()


"""
JUSTIFICACIOIN/ANALISIS
- Al tener un arbol de profundida 3 nos permite visualizar las reglas mas importantes y generales.
- Cuando se explica el modelo a un médico son un nivel de profundida=3 es mas entendible de como detectar una hipertensión.
"""



"""
RESOLUCION DE PREGUNTAS:

1. ¿Qué puedes decir de los valores de las métricas recall y precisión para cada una de las clases en cada modelo? ¿Cuál de estás métricas consideras que es más importante con base en la descripción del problema?

  Arbol de decision:
  - Clase NO: Precision es mayor que el Recall, es un modelo conservador, cuando dice "No tiene hipertensión" acierta con alta certeza (90%)
  - Clase SI: Recall es mayor que la Precision, es un modelo agresivo detectando enfermos, prioriza no dejar enfermos sin diagnosticar

  K-Vecinos:
  - Clase NO: Recall es mayor que la  Precision, el modelo detecta bien a los sanos, pero se equivoca 26 de cada 100 al descartar enfermos
  - Clase SI: Precision mayor que el Recall, el modelo cuando dice "Si" acierta el 85%, pero deja escapar al 27% de los enfermos reales con el recall que es 0.73

2. ¿Consideras que el rendimiento de los modelos es adecuado? Si no es así, ¿Cómo podrían mejorarse los resultados?

  Arbol de decision: Sí es adecuado                                                                                                                     
  - Accuracy 88.4%, Recall SI es 0.91, F1 es 0.89                                                                                                              
  - Para un problema clínico de detección de hipertensión, detectar el 91% de los enfermos es un resultado sólido y confiable, confirmado además por el bootstrapping con intervalo [0.85, 0.91]                                                                                                                                                                                                                                                                     
  
  K-Vecinos → Es mejorable, no es confiable para el contexto clínico
  - Accuracy de 79.1%, Recall SI de 0.73
  - Dejar sin diagnosticar al 27% de los enfermos reales (57 de 210 pacientes) no es aceptable en un contexto clínico


  Posibles mejoras:
  - Eliminar varibales con importancia=0. No suman mucho al modelo.
  - Podría probarse con distintos hiperparametros, tal vez con estos valores:
      values_max_depth = [4, 6, 8, 10, 12, 15, 20]
      values_min_samples_split = [2, 3, 4, 5, 10]
  - Podriamos balancear las clases (188 NO vs 210 SI), Esto implicaría modificar la data actual y tener una cantidad similar de clases entre SI y NO 
  

3. ¿Cuáles son las variables más significativas según el mejor modelo basado en árboles de decisión? Reflexiona sobre cómo este nuevo conocimiento podría ayudar a tomar decisiones en el contexto del problema.

 - Según el modelo tanto en k-vecinos y en arbol de decision, en los 2 predominan las variables de Glucosa y Colesterol
 - Existen variables que tienen importancia=0 como por ejemplo: edad, BMI, Nivel_Stres
 
 Reflexion sobre estas variables:
  - Ante una situación precaria de los pacientes o del contexto socio-economico donde se desarrollen estas evaluaciones, podría sugerirse los examenes de colesterol y de glucosa para descartar hipertension.
  - Sabiendo que el colesterol es una variable predomininante por su peso podria sugerirse acciones de prevencion a los pacientes como: control de dieta, actividad fisica constante, reduccion de grasas saturadas.
  - A nivel hospitalario podría sugerirse aumentar el control de pruebas de colesterol a la personas en grupo de riesgo, y luego ir con el resto de personas de manera gradual para descartar hipertension.
  - Aplicando el paso anterior de pruebas masivas de colesterol podriamos detectar casos antes de que aparezcan sintomas.
  - Al detectar la enfermedad en edad temprana tambien se puede reducir costos para tratar la enfermedad.
  - Al final el modelo no busca reemplazar al médico, pero si de que sea de gran apoyo para tomar decisiones.
  
 4. Si ambos modelos presentan resultados similares en las métricas de desempeño, ¿Cuál seleccionarías considerando el contexto clínico del problema? Justifica tu elección.
 
  - En este caso los datos finales de los 2 modelos no son similares, pero en caso si fueran similares se elegiría el arbol de decision.
  - El arbol de decision es mucho mas facil de explicar al médico, es mas interpretable, tienes reglas mas claras y sencillas de entender.
  - KNN te dice que un paciente tiene datos similares a estos otros 10 pacientes y solo hasta ahi nomas, luego el medico tiene que seguir pensando o calculando los datos sobre el paciente actual.
  
 
 5. ¿Qué indica el intervalo de confianza estimado sobre la estabilidad y confiabilidad del modelo seleccionado?

 - Estabilidad: Es estable ya que la diferencia entre el accuracy original VS el accuracy del boostraping es  0.8844 - 0.8841 es 0.0003, practicamente insignificante. Entonces el modelo tiende a generalizar muy bien.
 - Confiabilidad: La amplitud del intervalo de confianza es de 0.06 (6%) lo que indica una baja variabilidad, otra razon para decir que el modelo sabe generalizar muy bien.

"""












































