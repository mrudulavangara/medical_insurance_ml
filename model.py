import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load dataset
data = pd.read_csv("insurance.csv")

# Convert categorical to numerical
data['sex'] = data['sex'].map({'male':0, 'female':1})
data['smoker'] = data['smoker'].map({'no':0, 'yes':1})
data['region'] = data['region'].map({
    'southwest':0,
    'southeast':1,
    'northwest':2,
    'northeast':3
})

# Features & target
X = data.drop('charges', axis=1)
y = data['charges']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)
# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved successfully!")