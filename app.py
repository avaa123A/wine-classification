import pandas as pd
import pickle
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,confusion_matrix,
                             classification_report)

dataset=load_wine()
x=dataset.data
y=dataset.target

xtrain,xtest,ytrain,ytest=train_test_split(
    x,y,test_size=0.2,random_state=42
)

model=RandomForestClassifier(random_state=42).fit(xtrain,ytrain)
yhat=model.predict(xtest)
accuracy=accuracy_score(ytest,yhat)
print(accuracy)

dt=pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

dt.head()
dt.info()
dt.describe()
dt.shape

print(pd.Series(y).value_counts())
cm=confusion_matrix(ytest,yhat)
print(cm)

print(classification_report(ytest,yhat))

with open("wine_model.pkl","wb") as f:
    pickle.dump(model,f)


with open("wine_model.pkl","rb") as f:
    loaded=pickle.load(f)

new_predict=loaded.predict(xtest)
print(new_predict)

print(accuracy_score(ytest,new_predict))

