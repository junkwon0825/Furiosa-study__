import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

#1.data
datasets = fetch_california_housing()

x = datasets.data
y = datasets.target

print(x.shape, y.shape)   # (20640, 8) (20640,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.7,
    test_size=0.3,
    shuffle=True,
    random_state=294
)

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)


#2.model
model = nn.Sequential(
    nn.Linear(8,64),
    nn.ReLU(),

    nn.Linear(64,32),
    nn.ReLU(),

    nn.Linear(32,16),
    nn.ReLU(),

    nn.Linear(16,1)
).to(DEVICE)


#3.compile,train
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x, y):
    model.train()

    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 300

for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)

    if epoch % 10 == 0:
        print("epoch:{}, loss:{}".format(epoch, loss))


#4.evaluate,predict
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss = criterion(y_predict, y)

    return loss.item()

last_loss = evaluate(model, criterion, x_test, y_test)

print('test loss:', last_loss)

model.eval()

with torch.no_grad():
    y_predict = model(x_test)

y_predict = y_predict.detach().cpu().numpy().reshape(-1)
y_true = y_test.detach().cpu().numpy().reshape(-1)

mse = mean_squared_error(y_true, y_predict)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_predict)

print('MSE:', mse)
print('RMSE:', rmse)
print('R2:', r2)

print('예측값:', y_predict[:10])
print('실제값:', y_true[:10])