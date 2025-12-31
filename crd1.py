import pandas as pd
from sklearn.preprocessing import LabelEncoder
#read dataset
data=pd.read_csv("Credit Score Classification Dataset.csv")
print(data)
#check missing values
print(data.isnull().sum())
#remove irrelevant data
data=data.drop(["Gender","Marital Status"],axis=1)
#handle categorical values 
le=LabelEncoder()
a=['Education','Home Ownership']
for i in a:
   data[i]=le.fit_transform(data[i])
print(data)   
print(data.info())   
print(data.info())
print(data.head(5))
#handle duplicates values
print(data.duplicated().sum())
#split data into target variables 
x=data.drop(["Credit Score"],axis=1)
print(x)
y=data["Credit Score"]
print(y)
#handel imbalance data
#check data is imbalance or not
count_value=y.value_counts()
print(count_value)
#handel imbalance data
from imblearn.over_sampling import SMOTE
smote=SMOTE(sampling_strategy="all")
x,y=smote.fit_resample(x,y)
count_sm=y.value_counts()
#again check
count_value=y.value_counts()
print(count_value)


#split data into training and testing datasets
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=True,random_state=42,stratify=y)
print("shape of x_train",x_train.shape)
print("shape of y_test",y_test.shape)
print("shape of y_train",y_train.shape)
print("shape of x_test",x_test.shape)

#train the model using ml algorithm
#1 logistic regression
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr.fit(x_train,y_train)
#predict the values
y_predict=lr.predict(x_test)
print("_____prediction of y____\n",y_predict)
#accuracy
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_predict)
print("____accuracy of logistic regression___\n",accuracy*100,"%")
#2decision treee
from sklearn.tree import DecisionTreeClassifier
clf=DecisionTreeClassifier(criterion="gini",max_depth=3,random_state=42)
clf.fit(x_train,y_train)
y_pred=clf.predict(x_test)
print(data.loc[14: ])
#accuracy
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred)
print("____accuracy of Decision tree___\n",accuracy*100,"%")
#3 k nearest neighbour
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=3)
knn.fit(x_train,y_train)
y_pred_knn=knn.predict(x_test)
#accuracy
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred_knn)
print("____KNN___\n",accuracy*100,"%")
y_predictvalue=knn.predict([[25,50000,1,0,1]])
print("____prediction manually____\n")
print(y_predictvalue)
#4 Random forest regressor
from sklearn.ensemble import RandomForestClassifier
rfc=RandomForestClassifier(n_estimators=100,random_state=42)
rfc.fit(x_train,y_train)
y_pred_rfc=rfc.predict(x_test)
#accuracy
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred_rfc)
print("____RFC___\n",accuracy*100,"%")
#5 Naive Bayes Classifiers
from sklearn.naive_bayes import GaussianNB
gnb=GaussianNB()
gnb.fit(x_train,y_train)
y_pred_gnb=gnb.predict(x_test)
#accuracy
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred_rfc)
print("____GNB___\n",accuracy*100,"%")


