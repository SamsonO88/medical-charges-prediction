# load libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

"""### Data Loading, and Cleaning"""

# import data, and show general information of the dataframe
df = pd.read_csv(r"C:\Users\Dell\Documents\my_linux\repos_\medical-charges-prediction\medical-charges-pred\data\raw\insurance.csv")
display(df.info(), df.duplicated().sum())

# drop duplicates
df.drop_duplicates(inplace=True)

# distribution of categorical features
display(df["region"].value_counts(), df["smoker"].value_counts(), df["sex"].value_counts())

"""### Feature Transformation"""

# import label encoder
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
# perform label encoding on region, sex, smoker columns
df[['region', 'sex', 'smoker']] = df[['region', 'sex', 'smoker']].apply(le.fit_transform)

# scale down 'charges' feature
df["charges"] = round(df["charges"]/1000,2)
df.head()

"""### Training, Testing, and Evaluating the Model

#### d. Train a model on the data
"""

# import libraries
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Define 'X' dataframe, and 'y' dataframe
X = df.drop(["charges"], axis=1)
y = df[["charges"]]

# split the dataset into training, and testing set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=1)

regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(X_train, y_train)

# Make predictions using the testing set
y_pred = regr.predict(X_test)

"""#### e. Evaluate the model performance"""

# The coefficients
print("Coefficients: \n", regr.coef_)
# The mean squared error
print("Mean squared error: %.2f" % mean_squared_error(y_test, y_pred))
# The coefficient of determination: 1 is perfect prediction
print("Coefficient of determination: %.2f" % r2_score(y_test, y_pred))

"""####  f. Improve the model performance by Adding nonlinear relationship(Hint: consider only age as input)"""

# select features
X1 = df[["age"]]
y1 = df[["charges"]]

# split dataset into training and testing
X_train1, X_test1, y_train1, y_test1 = train_test_split(X1, y1, test_size=0.33, random_state=1)

regr1 = linear_model.LinearRegression()

# Train the model using the training sets
regr1.fit(X_train1, y_train1)

# Make predictions using the testing set
y_pred1 = regr1.predict(X_test1)

# The coefficients
print("Coefficients: \n", regr1.coef_)
# The mean squared error
print("Mean squared error: %.2f" % mean_squared_error(y_test1, y_pred1))
# The coefficient of determination: 1 is perfect prediction
print("Coefficient of determination: %.2f" % r2_score(y_test1, y_pred1))

"""#### --------------------------------------------------------------
#### f. (I)
#### Since smoking and obesity may have a harmful impact, we assume the combination of the two may be worse.
#### Build a model with the interaction effects of smokers and obesity. Obesity is considered for BMI >30)
"""

# select features for obesity and smokers
df1 = df[df["bmi"] > 30]
X2 = df1[["bmi","smoker"]]
y2 = df1[["charges"]]

# split into training and testing set
X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y2, test_size=0.33, random_state=1)

regr2 = linear_model.LinearRegression()

# Train the model using the training sets
regr2.fit(X_train2, y_train2)

# Make predictions using the testing set
y_pred2 = regr2.predict(X_test2)

# The coefficients
print("Coefficients: \n", regr2.coef_)
# The mean squared error
print("Mean squared error: %.2f" % mean_squared_error(y_test2, y_pred2))
# The coefficient of determination: 1 is perfect prediction
print("Coefficient of determination: %.2f" % r2_score(y_test2, y_pred2))

"""#### f. (II) Improve your regression model by putting a, and b together"""

# select features for obesity, smoker, and age
df2 = df[df["bmi"] > 30]
X3 = df2[["bmi","smoker", "age"]]
y3 = df2[["charges"]]

# split dataset into training and testing set
X_train3, X_test3, y_train3, y_test3 = train_test_split(X3, y3, test_size=0.33, random_state=1)

regr3 = linear_model.LinearRegression()

# Train the model using the training sets
regr3.fit(X_train3, y_train3)

# Make predictions using the testing set
y_pred3 = regr3.predict(X_test3)

# The coefficients
print("Coefficients: \n", regr3.coef_)
# The mean squared error
print("Mean squared error: %.2f" % mean_squared_error(y_test3, y_pred3))
# The coefficient of determination: 1 is perfect prediction
print("Coefficient of determination: %.2f" % r2_score(y_test3, y_pred3))