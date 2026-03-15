# Regresion Polinomial y Regresion Lasso
#
# Notebook unificado que entrena y compara ambos modelos sobre el dataset de alquiler de bicicletas.
#
# - Modelo 1: Regresion Polinomial (PolynomialFeatures + RobustScaler + LinearRegression)
# - Modelo 2: Regresion Lasso (PolynomialFeatures + RobustScaler + Lasso)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline

# =============================================================================
# 1. Carga y limpieza de datos
#
# Se carga el dataset y se eliminan filas duplicadas para evitar sesgo en el entrenamiento.
# =============================================================================

data = pd.read_csv('Datos_Etapa-1.csv')
# Elimina filas duplicadas para evitar sesgo en el modelo. Puede exista un dato repetido
# 50 veces, entonces el modelo aprende que esa combinacion o datos son muy importantes y se
# ajusta o alinea a ese tipo de dato
data = data.drop_duplicates()
print(f"Dimensiones del dataset: {data.shape}")
print(data.head())

# =============================================================================
# 2. Particion Train / Test
#
# Se divide el dataset en 80% entrenamiento y 20% test.
# =============================================================================

train_set, test_set = train_test_split(data, test_size=0.2, random_state=77)

print(f"Muestras de entrenamiento: {len(train_set)}")
print(f"Muestras de test: {len(test_set)}")

# =============================================================================
# 3. Feature Engineering
#
# One-Hot Encoding:
# Las variables categoricas (season, weathersit, time_of_day) se transforman con
# One-Hot Encoding para que el modelo las interprete correctamente. El encoder se
# ajusta solo con datos de entrenamiento para evitar data leakage.
#
# Variables numericas:
# - Regresion Polinomial: usa temp -> ["weekday", "temp", "atemp", "hum", "windspeed"]
# - Regresion Lasso: sin temp -> ["weekday", "atemp", "hum", "windspeed"]
# =============================================================================

nombres_variables_categoricas = ["season", "weathersit", "time_of_day"]

# Variables numericas por modelo
nombres_num_polinomial = ["weekday", "temp", "atemp", "hum", "windspeed"]
nombres_num_lasso = ["weekday", "atemp", "hum", "windspeed"]

# Configuracion del OneHotEncoder: Convierte categorias a columnas binarias (0 o 1).
# handle_unknown='ignore': si en Test aparece una categoria no vista en Train, pone 0 en todas sus columnas
# En fit() solo le mandamos datos de train para no mezclar con data del test
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoder.fit(train_set[nombres_variables_categoricas])


def transformar_df(df_input, nombres_variables_numericas):
    """Recibe un DataFrame (train o test), separa las variables numericas de las categoricas,
    aplica OneHotEncoder a las categoricas convirtiendolas en columnas binarias (0/1),
    y retorna un solo DataFrame con todas las columnas listas para el modelo."""
    df_num = df_input[nombres_variables_numericas].reset_index(drop=True)
    df_cat = df_input[nombres_variables_categoricas]

    columnas_encoded = encoder.get_feature_names_out(nombres_variables_categoricas)
    df_cat_encoded = pd.DataFrame(
        encoder.transform(df_cat),
        columns=columnas_encoded
    ).reset_index(drop=True)

    return pd.concat([df_num, df_cat_encoded], axis="columns")


# Variable objetivo
y_train = train_set['cnt']
y_test = test_set['cnt']

# --- Polinomial (con temp) ---
x_train_poly = transformar_df(train_set, nombres_num_polinomial)
x_test_poly = transformar_df(test_set, nombres_num_polinomial)

# --- Lasso (sin temp) ---
x_train_lasso = transformar_df(train_set, nombres_num_lasso)
x_test_lasso = transformar_df(test_set, nombres_num_lasso)

print(f"Features Polinomial: {x_train_poly.shape[1]}")
print(f"Features Lasso:      {x_train_lasso.shape[1]}")

# =============================================================================
# 4. Modelo 1: Regresion Polinomial
#
# Pipeline: PolynomialFeatures -> RobustScaler -> LinearRegression
# Se usa GridSearchCV con KFold (10 folds) para buscar el mejor grado polinomial entre 2 y 3.
# =============================================================================

# Pipeline: PolynomialFeatures -> RobustScaler -> LinearRegression
polynomial_regression = make_pipeline(
    PolynomialFeatures(),
    RobustScaler(),
    LinearRegression()
)

# KFold: divide los datos de entrenamiento en 10 partes (folds)
kfold_poly = KFold(n_splits=10, shuffle=True, random_state=77)

# Grados polinomiales 2 y 3
param_grid_poly = {
    'polynomialfeatures__degree': [2, 3]
}

# GridSearchCV busca el hiperparametro que da mejores resultados
grid_poly = GridSearchCV(
    polynomial_regression, param_grid_poly,
    cv=kfold_poly, scoring='neg_root_mean_squared_error', n_jobs=-1
)
grid_poly.fit(x_train_poly, y_train)

print(f"Mejores parametros: {grid_poly.best_params_}")
mejor_modelo_poly = grid_poly.best_estimator_

# Prediccion y evaluacion
y_pred_poly = mejor_modelo_poly.predict(x_test_poly)

rmse_poly = root_mean_squared_error(y_test, y_pred_poly)
mae_poly = mean_absolute_error(y_test, y_pred_poly)
r2_poly = r2_score(y_test, y_pred_poly)

print(f"RMSE: {rmse_poly:.4f}")
print(f"MAE:  {mae_poly:.4f}")
print(f"R2:   {r2_poly:.4f}")

# Deteccion de Overfitting/Underfitting
y_pred_train_poly = mejor_modelo_poly.predict(x_train_poly)
r2_train_poly = r2_score(y_train, y_pred_train_poly)

print(f"\n--- Deteccion de Overfitting/Underfitting ---")
print(f"R2 Train: {r2_train_poly:.4f}")
print(f"R2 Test:  {r2_poly:.4f}")
print(f"Diferencia: {abs(r2_train_poly - r2_poly):.4f}")

if abs(r2_train_poly - r2_poly) > 0.15:
    print("-> POSIBLE OVERFITTING")
elif r2_poly < 0.4:
    print("-> POSIBLE UNDERFITTING")
else:
    print("-> Ajuste razonable")

# =============================================================================
# 5. Modelo 2: Regresion Lasso
#
# Pipeline: PolynomialFeatures -> RobustScaler -> Lasso(max_iter=500, tol=0.001)
# Se usa GridSearchCV con KFold (10 folds) para buscar el mejor valor de alpha entre [1, 2, 3, 4, 5].
# =============================================================================

# Pipeline: PolynomialFeatures -> RobustScaler -> Lasso
lasso_pipeline = make_pipeline(
    PolynomialFeatures(),
    RobustScaler(),
    Lasso(max_iter=500, tol=0.001)
)

kfold_lasso = KFold(n_splits=10, shuffle=True, random_state=77)

param_grid_lasso = {
    'lasso__alpha': [1, 2, 3, 4, 5]
}

# GridSearchCV busca el mejor alpha
grid_lasso = GridSearchCV(
    lasso_pipeline, param_grid_lasso,
    cv=kfold_lasso, scoring='neg_root_mean_squared_error', n_jobs=-1
)
grid_lasso.fit(x_train_lasso, y_train)

print(f"Mejores parametros: {grid_lasso.best_params_}")
mejor_modelo_lasso = grid_lasso.best_estimator_

# Prediccion y evaluacion
y_pred_lasso = mejor_modelo_lasso.predict(x_test_lasso)

rmse_lasso = root_mean_squared_error(y_test, y_pred_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)

print(f"RMSE: {rmse_lasso:.4f}")
print(f"MAE:  {mae_lasso:.4f}")
print(f"R2:   {r2_lasso:.4f}")

# Analisis de variables seleccionadas por Lasso (sparsity)
modelo_lasso = mejor_modelo_lasso.named_steps['lasso']
coefs = modelo_lasso.coef_

print(f"Coeficientes totales: {len(coefs)}")
print(f"Coeficientes en cero: {np.sum(coefs == 0)}")
print(f"Variables seleccionadas: {np.sum(coefs != 0)}")

# Nombres de las features despues del PolynomialFeatures
poly = mejor_modelo_lasso.named_steps['polynomialfeatures']
feature_names = poly.get_feature_names_out(x_train_lasso.columns)

print("\n--- Variables que Lasso conservo ---")
for nombre, coef in zip(feature_names, coefs):
    if coef != 0:
        print(f"  {nombre}: {coef:.4f}")

print(f"\n--- Variables eliminadas por Lasso ---")
for nombre, coef in zip(feature_names, coefs):
    if coef == 0:
        print(f"  {nombre}")

# =============================================================================
# 6. Tabla comparativa
# =============================================================================

comparativa = pd.DataFrame({
    'Metrica': ['RMSE', 'MAE', 'R2'],
    'Reg. Polinomial': [round(rmse_poly, 4), round(mae_poly, 4), round(r2_poly, 4)],
    'Reg. Lasso': [round(rmse_lasso, 4), round(mae_lasso, 4), round(r2_lasso, 4)]
}).set_index('Metrica')

print(comparativa)