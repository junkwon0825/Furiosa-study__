import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)
#1.data
x = np.array([[1,2,3,4,5,6,7,8,9,10],
              [1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.3,1.9],
              [9,8,7,6,5,4,3,2,1,0]]).T
y = np.array([1,2,3,4,5,6,7,8,9,10])

print(x.shape, y.shape)   # (10,3), (10,)

x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)

x_mean = torch.mean(x, dim=0, keepdim=True)
x_std = torch.std(x, dim=0, keepdim=True)
x = (x - x_mean) / x_std

#2.model
model = nn.Sequential(
    nn.Linear(3,5),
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
    loss = train(model, criterion, optimizer, x, y)
    print("epoch:{}, loss:{}".format(epoch, loss))

#4.evaluate,predict
def evaluate(model, criterion, x, y):
    model.eval()
    with torch.no_grad():
        y_predict = model(x)
        loss = criterion(y_predict, y)
    return loss.item()

last_loss = evaluate(model, criterion, x, y)
print('최종 loss:', last_loss)

x_test = torch.tensor([[10,1.3,0]], dtype=torch.float32).to(DEVICE)
x_test = (x_test - x_mean) / x_std

model.eval()
with torch.no_grad():
    result = model(x_test)

print('예측값:', result)
print('예측값:', result.item())