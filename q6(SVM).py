from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC
import pandas as pd
import numpy as np
df = pd.read_csv("tumor_dataset.csv")
df["label"] = df["label"].map({'malignant':1,'benign':0})
X=df[["radius","texture","smoothness","perimeter"]].values
Y=df["label"].values
scale=StandardScaler()
X[:,1:]=scale.fit_transform(X[:,1:])
model=LinearSVC()
model.fit(X,Y)
df1 = pd.read_csv("tumor_test_dataset.csv")
Xt=df1[["radius","texture","smoothness","perimeter"]].values
x=df1[["radius","texture","smoothness","perimeter"]].values
df1["label"] = df1["label"].map({'malignant':1,'benign':0})
scale=StandardScaler()
Xt[:,1:]=scale.fit_transform(Xt[:,1:])
Yt=df1['label'].values
prediction=model.predict(Xt)
accuracy=accuracy_score(Yt,prediction)

print(f"accuracy : {accuracy}")


