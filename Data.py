
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
data = pd.read_excel(r"C:\Users\HP\OneDrive\Desktop\nsut\Research\data.xlsx")

# inspecting data 
print(data.head())
print(data.info())

# removing unneccesary columns
data.drop(columns=['id'], inplace=True)
# encoding
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

# separating features and target: y-target x-input
X = data.drop(columns=['diagnosis'])
y = data['diagnosis']

# data splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Scaling of data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

print(classification_report(y_test, y_pred))












