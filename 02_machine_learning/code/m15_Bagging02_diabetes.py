import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor


#1.data
x, y = load_diabetes(return_X_y=True)

# print(x.shape)   # (442, 10)
# print(y.shape)   # (442,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,
    random_state=444
)


#2.model
model = BaggingRegressor(
    estimator=DecisionTreeRegressor(),
    n_estimators=10,
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,
    bootstrap=True
)

# model = RandomForestRegressor(
#     n_estimators=100,
#     random_state=333,
#     n_jobs=-1
# )


#3.compile,train
model.fit(x_train, y_train)


#4.evaluate,predict
result = model.score(x_test, y_test)
print("최종점수 :", result)

y_pred = model.predict(x_test)

r2 = r2_score(y_test, y_pred)
print("r2 :", r2)

# 최종점수 : 0.5053871471159443
# r2 : 0.5053871471159443