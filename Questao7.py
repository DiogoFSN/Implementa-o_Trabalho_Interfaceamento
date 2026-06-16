import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# LEITURA DOS DADOS

dados = pd.read_excel("carga_eletrica.xlsx")
serie = dados.iloc[:,0].values.astype(float)

# CONSTRUÇÃO DOS PADRÕES
# Entradas: PA(k-1), PA(k-2), PA(k-24)
# Saída:    PA(k)

X = []
y = []
for k in range(24, len(serie)):
    X.append([
        serie[k-1],
        serie[k-2],
        serie[k-24]
    ])
    y.append(serie[k])
X = np.array(X)
y = np.array(y)

# TREINAMENTO / TESTE CEGO
# 80% treino / 20% teste

n_treino = int(0.8 * len(X))
X_train = X[:n_treino]
y_train = y[:n_treino]
X_test  = X[n_treino:]
y_test  = y[n_treino:]

# NORMALIZAÇÃO  ← CORREÇÃO APLICADA
# MLPRegressor com tanh satura com valores ~2000-3500
# StandardScaler resolve o problema de convergência
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_n = scaler_X.fit_transform(X_train)
y_train_n = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
X_test_n  = scaler_X.transform(X_test)

# PMC

rede = MLPRegressor(
    hidden_layer_sizes=(10,),
    activation='tanh',
    solver='adam',
    max_iter=5000,
    random_state=42
)
rede.fit(X_train_n, y_train_n)

# TESTE CEGO  ← desnormalizar antes das métricas

y_pred_n = rede.predict(X_test_n)
y_pred = scaler_y.inverse_transform(y_pred_n.reshape(-1, 1)).ravel()

# RMSE / MAPE
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"RMSE = {rmse:.3f} MW")
print(f"MAPE = {mape:.3f}%")


# PREVISÃO RECURSIVA — 24 PASSOS À FRENTE
# ← normalizar entrada e desnormalizar saída a cada passo
historico = list(serie)
previsoes = []
for i in range(24):
    ent_raw = np.array([[historico[-1], historico[-2], historico[-24]]])
    ent_n   = scaler_X.transform(ent_raw)
    prox_n  = rede.predict(ent_n)[0]
    prox    = scaler_y.inverse_transform([[prox_n]])[0, 0]
    previsoes.append(prox)
    historico.append(prox)

print("\nPREVISÕES 24h À FRENTE")
for i, p in enumerate(previsoes):
    print(f"h+{i+1:02d}: {p:.2f} MW")
