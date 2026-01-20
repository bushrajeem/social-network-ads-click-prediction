import pandas as pd
import numpy as np
import gradio as gr
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#data loading
df = pd.read_csv("D:\python\social network Ads click\Social_Network_Ads.csv")
df.head()
df.shape

#data preprocessing
# Dropping unnecessary column
df = df.drop(columns=["User ID"])

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

categorical_features = ["Gender"]
numerical_features = ["Age", "EstimatedSalary"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)
#train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#pipline creation
pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", LogisticRegression())
    ]
)

#primary model selection
#Selected Model: Logistic Regression
#Justification: As click prediction is a binary classification problem, logistic regression is well suited. The dataset is small and tabular, and logistic regression provides good performance and fast training.

#model training
pipeline.fit(X_train, y_train)

#cross validation
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")

print("CV Mean Accuracy:", cv_scores.mean())
print("CV Std Dev:", cv_scores.std())

#hyperparameter tuning
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear"]
}
grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy"
)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

#best model selection
best_model = grid.best_estimator_

#model performance evaluation
y_pred = best_model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

#web interface with Gradio
with open("social_network_ads_model.pkl", "wb") as file:
    pickle.dump(best_model, file)



