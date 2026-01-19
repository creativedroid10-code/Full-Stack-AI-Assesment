import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN,Dense
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv('Msft_Data.csv')

print(df.head())
print(df.columns)
print(df.info())

df['date'] = pd.to_datetime(df['date'])

df = df.reset_index(drop=True)

print("Date range")
print(df['date'].min(), "to", df['date'].max())

# Selected OHLCV features for time-series prediction
features = ['open' , 'high','low','close','volume']
data = df[features]

print("Features which are selected:")
print(features)

def create_sequences(data, lookback=60):
    x= []
    y = []

    for i in range(lookback,len(data)):
        x.append(data[i-lookback:i])
        y.append(data[i,3])

        return np.array(x), np.array(y)   


scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

x,y = create_sequences(scaled_data,lookback=60)

print("X shape:",x.shape)
print("y shape:",y.shape)


split_index = int(len(x)*0.8)

x_train = x[:split_index]
x_test = x[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]


print("Train Set Shape:")
print("x_train:",x_train.shape)
print("y_train:",y_train.shape)

print("Test Set Shape:")
print("x_test:",x_test.shape)
print("y_test:",y_test.shape)


# Simple RNN model with one hidden layer
model = Sequential()
model.add(SimpleRNN(50,activation = 'tanh',input_shape = (x_train.shape[1],x_train.shape[2])))
model.add(Dense(1))


# Adam optimizer and Mean Squared Error loss
model.compile(optimizer = 'adam',loss = 'mse')

model.summary()

# Model training

history = model.fit(x_train,y_train,epochs = 10,batch_size=32,verbose = 1)
loss = model.evaluate(x_test,y_test)
print("Test loss",loss)