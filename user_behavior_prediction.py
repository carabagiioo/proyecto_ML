import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv('users_behavior.csv')

# Segmentación 60/20/20
df_train, df_rest = train_test_split(df, test_size=0.40, random_state=12345)
df_valid, df_test = train_test_split(df_rest, test_size=0.50, random_state=12345)

features_train = df_train.drop(['is_ultra'], axis=1)
target_train = df_train['is_ultra']
features_valid = df_valid.drop(['is_ultra'], axis=1)
target_valid = df_valid['is_ultra']
features_test = df_test.drop(['is_ultra'], axis=1)
target_test = df_test['is_ultra']

print("Tamaño de los conjuntos:")
print("Entrenamiento:", len(df_train), "filas")
print("Validación:", len(df_valid), "filas")
print("Prueba:", len(df_test), "filas\n")

# Búsqueda de hiperparámetros
best_tree_score = 0
for depth in range(1, 11):
    model = DecisionTreeClassifier(random_state=12345, max_depth=depth)
    model.fit(features_train, target_train)
    score = accuracy_score(target_valid, model.predict(features_valid))
    if score > best_tree_score:
        best_tree_score = score
        best_tree_depth = depth

best_forest_score = 0
for est in range(10, 51, 10):
    for depth in range(1, 11):
        model = RandomForestClassifier(random_state=12345, n_estimators=est, max_depth=depth)
        model.fit(features_train, target_train)
        score = accuracy_score(target_valid, model.predict(features_valid))
        if score > best_forest_score:
            best_forest_score = score
            best_forest_est = est
            best_forest_depth = depth

model_log = LogisticRegression(random_state=12345, solver='lbfgs')
model_log.fit(features_train, target_train)
log_score = accuracy_score(target_valid, model_log.predict(features_valid))

print("Exactitud en Validación:")
print("Árbol:", best_tree_score, "(Profundidad:", best_tree_depth, ")")
print("Bosque:", best_forest_score, "(Árboles:", best_forest_est, "Profundidad:", best_forest_depth, ")")
print("Regresión Logística:", log_score, "\n")

# Prueba Final con el mejor modelo (Bosque)
final_model = RandomForestClassifier(random_state=12345, n_estimators=best_forest_est, max_depth=best_forest_depth)
final_model.fit(features_train, target_train)
final_score = accuracy_score(target_test, final_model.predict(features_test))

print("Exactitud Final en Prueba:", final_score)

# Prueba de Cordura
respuesta_mas_comun = target_train.value_counts().idxmax()
predicciones_tontas = pd.Series(respuesta_mas_comun, index=target_test.index)
sanity_score = accuracy_score(target_test, predicciones_tontas)

print("Prueba de Cordura (Sanity Check):", sanity_score)


''' me estuve ayudando de la IA para mas que nada la muestra de los datos, pues era bastante confuso tenerlo sin separaciones'''
''' y al parecer tambien es bueno el llamado 'examen de cordura' que es basicamente el score del modelo'''