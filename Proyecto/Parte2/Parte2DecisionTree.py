import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, ConfusionMatrixDisplay
from sklearn.feature_selection import SelectKBest, f_classif

from importlib.metadata import version


ruta = 'Datos_hipertension.csv'
# your code here
data_raw = pd.read_csv(ruta, sep=';', encoding='latin-1')

# *******************************************
# 1. Exploracion y perfilamiento de los datos
# Resumen: Aqui se han encontrado un total de 1990 registro con 13 columnas.
# No hay data duplicada. No hay valores nulos en ninguna columna.
# var numericas: ['Edad', 'Ingesta_Sal', 'Nivel_Stres', 'Colesterol', 'Duración_Sueño', 'BMI', 'Glucosa']
# var categoricas: ['Medicación', 'Historia_Familiar', 'Actividad_Fisica', 'Fumador', 'Enfermedad_Corazon']
# var objetivo: ['Hipertension']


print(f'data_raw_shape:\n{data_raw.shape}') # num filas y columnas
print(f'\ndata_raw.head():\n{data_raw.head()}') # retorna los 5 primeros registros

data = data_raw.copy()


# elimina duplicados
data.duplicated().sum()
print(f'data count after duplicated delete:\n{data.shape}')
# elimina valores nulos
data.isna().sum()
print(f'data count after nullable delete:\n{data.shape}')
# divide en 80/20 train/test data
train, test = train_test_split(data, test_size=0.2, random_state=77)
# elimina columna objetivo y te quedas con el resto
x_train = train.drop(['Hipertension'],axis="columns")
# elimina columna objetivo
y_train = train['Hipertension']




# *******************************************************
# 2. Construccion del pipeline y preparacion de los datos


# definimos strategy para variables numericas
num_imputer = SimpleImputer(strategy="median")
# definimos strategy para variables categoricas
cat_imputer = SimpleImputer(strategy='most_frequent')

# int, float con tipo de datos para variables numericas
numeric_features = list(x_train.select_dtypes(include=[int,float]).columns)
print(f'numeric_features: {numeric_features}')
# int, float son excluidas para variables categoricas
categorical_features = list(x_train.select_dtypes(exclude=[int,float]).columns)
print(f'categorical_features: {categorical_features}')

# imputar variables
# crea un imputer
imputer = ColumnTransformer(
    transformers=[
        ("num", num_imputer, numeric_features),
        ("cat", cat_imputer, categorical_features)
    ],
    verbose_feature_names_out=False
).set_output(transform="pandas") # con este param se le indica que salida del transformer sea un dataFrame

# sparse_output=false sirve para que el objeto OneHotEncoder retorne un array con todos los valores posibles despues
# de la transformacion de categoricas a binarias (numericas): Genero_M y Genero_F
onehot_encoder = OneHotEncoder(sparse_output=False)

encoder = ColumnTransformer(
    transformers=[
        ("num", 'passthrough', numeric_features), # el passthrough indica q las numericas no van a ser alteradas
        ("cat", onehot_encoder, categorical_features) # las categoricas si van a ser modificadas usando el onehot_encoder
    ],
    verbose_feature_names_out=False #
)

decision_tree = DecisionTreeClassifier(random_state=77)

steps = [
    ("imputer", imputer),
    ("encoder", encoder),
    ("model", decision_tree),
]
kfold = KFold(n_splits=10, shuffle=True, random_state=77)

pipeline = Pipeline(steps)


# Justificacion:
# - Se ha optado por la validacion cruzada de 10-1  bloques para tener una mayor distribucion en el entrenamiento
# - se ha optado por aplicar el pipeline ya que dentro del pipeline se puede imputar. A pesar de que en la data de
#  entrenamiento no tenemos ningun campo en null, puede que en la ata de test si exista o en ya ambiente productivo
#  si exista, entonces si es recomendable imputar
# - EL algoritmo de arbol de decision no requiere que se convierta de categoricas a numerias, pero lib de sklearn si lo
# necesito, es por eso que se hace la transformacion dentro del ColumnTransformer que es almacenado en la variable enconder,



# 3. Construccion del modelo de arboles de decision

# valores_imputer = ['mean', 'median']
valores_criterion = ['entropy', 'gini']
valores_max_depth = [4,6,8,10,12]
valores_min_samples_split = [3,4,5]

param_grid = {
    # 'imputer__num__strategy': valores_imputer,
    'model__criterion': valores_criterion,
    'model__max_depth': valores_max_depth,
    'model__min_samples_split': valores_min_samples_split
}

grid = GridSearchCV(pipeline, param_grid, cv=kfold, scoring="accuracy")
grid.fit(x_train, y_train)


# seleccionando el mejor modelo
best_model = grid.best_estimator_
best_params = grid.best_params_
print(f'mejor modelo: {best_model}')
print(f'mejor params: {best_params}')



# fase de test del modelo de arbol de decisiones
x_test = test.drop(['Hipertension'],axis=1)
y_test = test['Hipertension']
y_pred = best_model.predict(x_test)

ConfusionMatrixDisplay.from_estimator(best_model, x_test, y_test)

plt.show()


p43 = confusion_matrix(y_test, y_pred)
print(classification_report(y_test, y_pred))


# 4. Construccion del modelo utilizando k-vecinos




# 5. Elaboracion de la tabla comparativa




# 6. Estimación de intervalos de confianza mediante bootstrapping




# 7. Utilizando el modelo de árboles de decisión, hasta con una profundidad de tres (3)
