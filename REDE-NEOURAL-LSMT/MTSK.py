import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

np.random.seed(0)
data = np.sin(np.linspace(0, 20, 100)) * 10 + 25 + np.random.normal(0, 1, 100)

df = pd.DataFrame(data, columns=["Temperatura"])

print(df.head())

plt.plot(df)
plt.title("Temperaturas Diárias")
plt.xlabel("Dias")
plt.ylabel("Temperatura (°C)")
plt.show()

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df)

look_back = 30
X, y = [], []
for i in range(len(scaled_data) - look_back):
    X.append(scaled_data[i:(i + look_back), 0])
    y.append(scaled_data[i + look_back, 0])

X, y = np.array(X), np.array(y)

train_size = int(len(X) * 0.8)
test_size = len(X) - train_size
X_train, X_test = X[0:train_size, :], X[train_size:len(X), :]
y_train, y_test = y[0:train_size], y[train_size:len(y)]

X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

model = Sequential()
model.add(LSTM(50, input_shape=(look_back, 1)))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

model.fit(X_train, y_train, epochs=100, batch_size=1, verbose=0)

train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
y_train = scaler.inverse_transform([y_train])
test_predict = scaler.inverse_transform(test_predict)
y_test = scaler.inverse_transform([y_test])

train_score = np.sqrt(mean_squared_error(y_train[0], train_predict[:,0]))
print(f"RMSE no conjunto de treino: {train_score:.2f} °C")
test_score = np.sqrt(mean_squared_error(y_test[0], test_predict[:,0]))
print(f"RMSE no conjunto de teste: {test_score:.2f} °C")

train_predict_plot = np.empty_like(scaled_data)
train_predict_plot[:, :] = np.nan
train_predict_plot[look_back:len(train_predict)+look_back, :] = train_predict

test_predict_plot = np.empty_like(scaled_data)
test_predict_plot[:, :] = np.nan
test_predict_plot[len(train_predict)+look_back:len(scaled_data), :] = test_predict

plt.figure(figsize=(12, 7))
plt.plot(scaler.inverse_transform(scaled_data), label='Dados Originais', color='blue')
plt.plot(train_predict_plot, label='Previsões de Treino', color='green')
plt.plot(test_predict_plot, label='Previsões de Teste', color='red')
plt.title("Previsão de Temperatura com LSTM")
plt.xlabel("Dias")
plt.ylabel("Temperatura (°C)")
plt.legend()
plt.show()