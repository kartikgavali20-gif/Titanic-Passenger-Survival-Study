import pandas as pd

from sklearn.tree import DecisionTreeClassifier


# Load dataset

df = pd.read_csv("train.csv")


# Cleaning data

df['Age'] = df['Age'].fillna(df['Age'].mean())

df['Sex'] = df['Sex'].map({
    'male':0,
    'female':1
})


# Features

X = df[['Pclass','Sex','Age','Fare']]

y = df['Survived']


# Create model

model = DecisionTreeClassifier()


# Train model

model.fit(X,y)


# New passenger details

# Pclass, Sex, Age, Fare

passenger = [[3,0,25,7.25]]


# Prediction

result = model.predict(passenger)


if result[0] == 1:

    print("Passenger Survived")

else:

    print("Passenger Did Not Survive")