import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

#1.data
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.7,
    test_size=0.3,
    shuffle=True,
    random_state=294,
    stratify=y,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("=========================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("=========================================")


#2.model
model = nn.Sequential(
    nn.Linear(30,64),
    nn.ReLU(),

    nn.Linear(64,64),
    nn.ReLU(),

    nn.Linear(64,64),
    nn.ReLU(),

    nn.Linear(64,32),
    nn.SiLU(),

    nn.Linear(32,16),
    nn.ReLU(),

    nn.Linear(16,1),
    nn.Sigmoid()
).to(DEVICE)


#3.compile,train
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, x, y):
    model.train()

    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 100

for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch:{}, loss:{}".format(epoch, loss))


#4.evaluate,predict
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss = criterion(y_predict, y)

    return loss.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print('최종 loss:', last_loss)

model.eval()

with torch.no_grad():
    y_predict = model(x_test)

# y_predict = (y_predict >= 0.5).int()
y_predict = np.round(y_predict.detach().cpu().numpy()).ravel()
y_test = y_test.detach().cpu().numpy().ravel()

acc = accuracy_score(y_test, y_predict)

print('accuracy:', acc)
print('예측값:', y_predict[:10].squeeze())
print('실제값:', y_test[:10].squeeze())