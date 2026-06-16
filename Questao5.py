import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# LEITURA DOS DADOS

arquivo = "ball_pt.xlsx"

dados = pd.read_excel(arquivo)

print(dados.head())

# Ajuste os nomes das colunas caso necessário
X = dados[['v1','v2']].values
y = dados['y'].values

# NORMALIZAÇÃO

scaler_x = StandardScaler()
scaler_y = StandardScaler()

Xn = scaler_x.fit_transform(X)

yn = scaler_y.fit_transform(
    y.reshape(-1,1)
)

# REDE PMC 2-4-1

modelo = Sequential()

modelo.add(
    Dense(
        4,
        activation='tanh',
        input_shape=(2,)
    )
)

modelo.add(
    Dense(
        1,
        activation='linear'
    )
)

modelo.compile(
    optimizer=Adam(learning_rate=0.01),
    loss='mse'
)

# TREINAMENTO

historico = modelo.fit(
    Xn,
    yn,
    epochs=1000,
    verbose=0
)

# PREDIÇÃO

y_pred_norm = modelo.predict(Xn)

y_pred = scaler_y.inverse_transform(
    y_pred_norm
)

# MÉTRICAS

rmse = np.sqrt(
    mean_squared_error(y, y_pred)
)

r2 = r2_score(y, y_pred)

print("\nRESULTADOS")
print(f"RMSE = {rmse:.5f}")
print(f"R²   = {r2:.5f}")

# PESOS DA REDE

print("\nPESOS E BIAS")

for i, camada in enumerate(modelo.layers):

    pesos, bias = camada.get_weights()

    print(f"\nCamada {i+1}")
    print("Pesos:")
    print(pesos)

    print("Bias:")
    print(bias)

# CURVA DE TREINAMENTO

plt.figure(figsize=(8,4))

plt.plot(historico.history['loss'])

plt.xlabel("Épocas")
plt.ylabel("MSE")
plt.title("Erro de Treinamento")

plt.grid(True)

plt.show()

# REAL x PREVISTO

plt.figure(figsize=(8,5))

plt.scatter(
    y,
    y_pred,
)

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()]
)

plt.xlabel("Posição Real (pol)")
plt.ylabel("Posição Prevista (pol)")
plt.title("PMC 2-4-1")

plt.grid(True)

plt.show()
