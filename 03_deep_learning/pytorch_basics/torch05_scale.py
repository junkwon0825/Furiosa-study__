import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available() # 상수 고정값-> 대문자
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__,'사용 DEVICE :', DEVICE)

# exit()
#1. data
x = np.array([1,2,3])
y = np.array([1,2,3])

# x = torch.FloatTensor(x)
# print(x)
# print(x.shape) #torch.Size([3])
# print(x.size()) #torch.Size([3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
print(x)
print(x.shape) #torch.Size([3, 1])
print(x.size()) #torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())

#요즘에 요거쓴다.
# x = torch.tensor(x, dtype=torch.float32)
# y = torch.tensor(y, dtype=torch.float32)
# print(x)
# print(x.size())

##################### Standard Scaling #####################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean) / x_std
############################################################


#2.model 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1)) # 아웃풋, 인풋
model = nn.Linear(1,1).to(DEVICE) # 인풋, 아웃풋

#3. compile, train
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y) # loss = mse() sigma(y-hypothesis)^2

    loss.backward() # 기울기(gradient)값 까지만 계산.

    optimizer.step() # 가중치 갱신이 들어간다.

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss:{}".format(epoch,loss))

#4.평가, 예측
#loss - model.evaluate(x,y)
def evaluate(model,criterion,x,y):
    model.eval() # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y,y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

result = model((torch.Tensor([[4]]).to(DEVICE) - x_mean)/x_std)
print('4의 예측값 :', result)
print('4의 예측값 :', result.item())
