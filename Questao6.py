import numpy as np
import pandas as pd
import openpyxl

from sklearn.neural_network import MLPClassifier

# LEITURA DOS DADOS

arquivo = "dadosTrafos.xlsx"

wb = openpyxl.load_workbook(arquivo, data_only=True)

# TREINAMENTO

dados_train = []

ws = wb["tab_treinamento"]

for row in ws.iter_rows(min_row=2, values_only=True):

    if row[0] is None:
        continue

    valores = [float(x.replace(',', '.'))
               for x in row[0].split()]

    dados_train.append(valores)

dados_train = pd.DataFrame(
    dados_train,
    columns=["x1","x2","x3","classe"]
)

# TESTE

dados_test = []

ws = wb["tab_teste"]

for row in ws.iter_rows(min_row=2, values_only=True):

    if row[0] is None:
        continue

    valores = [float(x.replace(',', '.'))
               for x in row[0].split()]

    dados_test.append(valores)

dados_test = pd.DataFrame(
    dados_test,
    columns=["x1","x2","x3"]
)

# MATRIZES

X = dados_train[["x1","x2","x3"]].values

y = dados_train["classe"].values

# sklearn usa 0 e 1

y_bin = np.where(y == -1, 0, 1)

# TREINAMENTO 1

pmc1 = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='tanh',
    solver='lbfgs',
    random_state=1,
    max_iter=5000
)

pmc1.fit(X,y_bin)

# TREINAMENTO 2

pmc2 = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation='tanh',
    solver='lbfgs',
    random_state=7,
    max_iter=5000
)

pmc2.fit(X,y_bin)

# PESOS

print("\nTREINAMENTO 1")

print("W1")
print(pmc1.coefs_[0])

print("b1")
print(pmc1.intercepts_[0])

print("W2")
print(pmc1.coefs_[1])

print("b2")
print(pmc1.intercepts_[1])

print("\nÉpocas =", pmc1.n_iter_)

# PESOS TREINAMENTO 2

print("\nTREINAMENTO 2")

print("W1")
print(pmc2.coefs_[0])

print("b1")
print(pmc2.intercepts_[0])

print("W2")
print(pmc2.coefs_[1])

print("b2")
print(pmc2.intercepts_[1])

print("\nÉpocas =", pmc2.n_iter_)

# CLASSIFICAÇÃO DAS NOVAS AMOSTRAS

Xteste = dados_test.values

y1 = pmc1.predict(Xteste)
y2 = pmc2.predict(Xteste)

y1 = np.where(y1 == 0,-1,1)
y2 = np.where(y2 == 0,-1,1)

resultado = dados_test.copy()

resultado["y(T1)"] = y1
resultado["y(T2)"] = y2

print(resultado)
