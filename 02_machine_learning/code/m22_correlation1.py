import numpy as np
import pandas as pd
import os
import pickle
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier


#1.data
datasets = load_iris()

print(datasets.feature_names)

x = datasets['data']
y = datasets.target

df = pd.DataFrame(x, columns=datasets.feature_names)
print(df)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.8,
    random_state=444,
    stratify=y
)


#2.model
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=4,
    random_state=377,
    eval_metric='mlogloss'
)


#3.compile,train
model.fit(x_train, y_train)


#4.evaluate,predict
y_pred = model.predict(x_test)

acc = accuracy_score(y_test, y_pred)

print("accuracy :", acc)


# 저장 폴더 생성
path = './_save/iris/'
# os.makedirs(path, exist_ok=True)


# # =========================
# # 1. joblib save
# # =========================
# joblib.dump(
#     model,
#     path + 'iris_xgb_joblib.joblib'
# )

# print("joblib 저장 완료")


# # =========================
# # 2. pickle save
# # =========================
# with open(path + 'iris_xgb_pickle.pkl', 'wb') as f:
#     pickle.dump(model, f)

# print("pickle 저장 완료")


# =========================
# 3. joblib load
# =========================
model_joblib = joblib.load(
    path + 'iris_xgb_joblib.joblib'
)

y_pred_joblib = model_joblib.predict(x_test)

acc_joblib = accuracy_score(
    y_test,
    y_pred_joblib
)

print("joblib load accuracy :", acc_joblib)


# =========================
# 4. pickle load
# =========================
with open(path + 'iris_xgb_pickle.pkl', 'rb') as f:
    model_pickle = pickle.load(f)

y_pred_pickle = model_pickle.predict(x_test)

acc_pickle = accuracy_score(
    y_test,
    y_pred_pickle
)

print("pickle load accuracy :", acc_pickle)