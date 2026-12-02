#Pytorch 2.0부터 사용가능
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
# print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

#1. 데이터
x=np.array([1,2,3])
y=np.array([1,2,3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

############################## Standard Scaling ##############################
x_mean=torch.mean(x)    # 평균
x_std=torch.std(x)      # 표준편차
x=(x-x_mean)/x_std
##############################################################################


#2. 모델 구성
# model = nn.Linear(1, 1).to(DEVICE)
model = nn.Sequential(
    nn.Linear(1,5),
    nn.Linear(5,4),
    nn.Linear(4,3),
    nn.Linear(3,2),
    nn.Linear(2,1),
).to(DEVICE)

#3. 컴파일 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.055)
# optimizer = optim.SGD(model.parameters(), lr=0.01)


def train(model, criterion, optimizer, x, y):
    # model.train()       # 디폴트가 model.train() 때문에 주석처리 해도 된다.
    optimizer.zero_grad()
    hypothesis = model(x) #여기까지 순전파

    loss = criterion(hypothesis, y) #loss = mse() 시그마(y-hypothesis)^2/n
    loss.backward() #기울기(gradient)값 계산.

    optimizer.step() #가중치 갱신이 들어간다.
    
    return loss.item()

epochs =100
for epoch in range(1,epochs+1):
    loss = train(model,criterion,optimizer,x,y)
    print("epoch:{}, loss:{}".format(epoch,loss))

#4. 평가 예측
def evaluate(model,criterion,x,y):
    model.eval()    # 평가모드(dropout과 batchnorm을 배제)

    with torch.no_grad():
        y_predict=model(x)
        loss2=criterion(y,y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print('최종 loss:', last_loss)

result = model((torch.Tensor([[4]]).to(DEVICE)-x_mean)/x_std)
print('4의 예측값:', result)
print('4의 예측값:', result.item())
