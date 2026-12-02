import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

#1.data
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

# 7:3 split
x_train = x[:7]
y_train = y[:7]

x_test = x[7:]
y_test = y[7:]


x_train = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)

x_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

############################## Standard Scaling ##############################
x_mean = torch.mean(x_train)
x_std = torch.std(x_train)

x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##############################################################################

print('x_train shape:', x_train.shape)
print('y_train shape:', y_train.shape)
print('x_test shape:', x_test.shape)
print('y_test shape:', y_test.shape)

#2.model
model = nn.Sequential(
    nn.Linear(1,5),
    nn.Linear(5,4),
    nn.Linear(4,3),
    nn.Linear(3,2),
    nn.Linear(2,1),
).to(DEVICE)

#3.compile,train
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.055)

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

train_loss = evaluate(model, criterion, x_train, y_train)
test_loss = evaluate(model, criterion, x_test, y_test)

print('train loss:', train_loss)
print('test loss:', test_loss)

model.eval()

with torch.no_grad():
    result = model(x_test)

print('x_test:', x_test)
print('예측값:', result)
print('실제값:', y_test)