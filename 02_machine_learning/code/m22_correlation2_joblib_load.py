from sklearn.datasets import load_iris

#1. 데이터

import joblib
path = './save/joblib'
df = joblib.load(path + 'm22P_corr_save.joblib')

print(df)

print("========== 상관관계 히트맵 ==========")
print(df.corr())

import matplotlib.pyplot as plt
import seaborn as sns
sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True)
plt.show()

#pip install seaborn
