#Data
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


#Preprocessiong
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


#Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RandomizedSearchCV


#Evaluation
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import recall_score

#Saving
import joblib


#Data Collection
df = pd.read_csv("diabetes_prediction_dataset.csv")
print(df.head())
##df.info()
df["diabetes"].value_counts()
df.shape




#Train_Test_Data
X =df[["gender", "age",
       "hypertension", "heart_disease",
       "smoking_history", "bmi",
       "HbA1c_level", "blood_glucose_level"]]

y =df["diabetes"]

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    random_state=42,
    stratify=y
    )

numerical_data = [ "age","hypertension",
                   "heart_disease", "bmi",
                    "HbA1c_level", "blood_glucose_level"
                 ]

categorical_data =["gender", "smoking_history"]











#Cleaning Data


#if model needs scaleing
scaled_data = ColumnTransformer([
    ("numeric", StandardScaler(),numerical_data),
    ("categorical", OneHotEncoder(handle_unknown="ignore"),categorical_data)
])

# if model didn't need scaling

non_scaled_data = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"),categorical_data),
    ("numeric", "passthrough",numerical_data),
])


'''scaled_data2=scaled_data.fit_transform(X_train)
scaled_df = pd.DataFrame(
    scaled_data2,
    columns=scaled_data.get_feature_names_out()
    )
scaled_df.head()'''






#chooce model

model = {
    "KNN" :Pipeline([
        ("preprocessor",scaled_data),
        ("model",KNeighborsClassifier(n_neighbors=7))
    ]),


    "SVC" :Pipeline([
        ("preprocessor",scaled_data),
        ("model",SVC())
    ]),

    "Random forest" :Pipeline([
        ("preprocessor",non_scaled_data),
        ("model",RandomForestClassifier(random_state=42))
    ]),

    "DecisionTree" :Pipeline([
        ("preprocessor",non_scaled_data),
        ("model",DecisionTreeClassifier())
    ]),

    "LogisticRegression" :Pipeline([
        ("preprocessor",scaled_data),
        ("model",LogisticRegression(random_state=42))
    ]),


}

for name,model in model.items():
  score = cross_val_score(
      model,
      X_train,
      y_train,
      scoring ="recall"
  )
  model.fit(X_train,y_train)
  prediction = model.predict(X_test)
  accuracy = accuracy_score(y_test,prediction)
  recall = recall_score(y_test,prediction)
  print(name,accuracy,score.mean(),recall)










#Decision tree highest recall
finished_model = Pipeline([
    ("preprocessor",non_scaled_data),
    ("model",DecisionTreeClassifier(random_state=42,
                                    class_weight="balanced"))
])

best_params = {
    "model__max_depth":[5,10,15,20],
    "model__min_samples_split":[5,10,15,20],
    "model__min_samples_leaf":[5,10,15,20],
    "model__criterion": ["gini", "entropy"]
}

best_param= RandomizedSearchCV(
    finished_model,
    best_params,
    n_iter =5,
    cv =5,
    scoring ="recall"
)



#training
best_param.fit(X_train,y_train)
print("best model is: ",best_param.best_estimator_)
print("best param is: ",best_param.best_params_)
print("recall is: ",best_param.best_score_)


#prediction
prediction = best_param.predict(X_test)


#evaluation
accuracy = accuracy_score(y_test,prediction)
print("accuracy is: ",accuracy)
print("confusion matrix :",confusion_matrix(y_test, prediction))
print("classification report: ",classification_report(y_test, prediction))

finished_model = best_param.best_estimator_








#saving

joblib.dump(finished_model,"finished model.pkl")






new_data =pd.DataFrame([{
    "gender":"male",
    "age":35,
    "hypertension":1,
    "heart_disease":1,
    "smoking_history":"never",
    "bmi":25,
    "HbA1c_level":6.8,
    "blood_glucose_level":140


}])

pred = finished_model.predict(new_data)

if pred[0] == 1:
  print("diabetes")
else:
  print("no diabetes")
