import pandas as pd
import pickle

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# Load dataset
dataset = pd.read_csv("KNN.csv")

# Split input and output
X = dataset[['Height','Weight']]
y = dataset['Class']

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Scale features
sc = StandardScaler()
X = sc.fit_transform(X)

# Train model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X,y)

# Save model
pickle.dump((model,sc,le),open("models/knn_model.pkl","wb"))

print("KNN model trained and saved")