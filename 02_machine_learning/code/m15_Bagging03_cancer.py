import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier


#1.data
x, y = load_breast_cancer(return_X_y=True)

# print(x.shape)   # (442, 10)
# print(y.shape)   # (442,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,
    random_state=444
)


#2.model
model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=10,
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,
    bootstrap=True
)

# model = RandomForestClassifier(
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

acc = accuracy_score(y_test, y_pred)
print("accuracy_score :",acc)

# 최종점수 : 0.9385964912280702
# accuracy_score : 0.9385964912280702