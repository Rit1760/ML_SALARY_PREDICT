import pandas as pd
from datetime import datetime
from sklearn.linear_model import LinearRegression
import joblib

# Read data
df = pd.read_csv("Book1.csv")
df['Date-of-Birth'] = pd.to_datetime(df['Date-of-Birth'], format="%d-%m-%Y")

# Feature Engineering
current_year = datetime.now().year
df['Age'] = current_year - df['Date-of-Birth'].dt.year
df.drop(['Name', 'Date-of-Birth'], axis=1, inplace=True)

# Train model
X = df[['experience', 'Age']]
y = df['salary']
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "salary_model.pkl")
print("✅ Model saved successfully!")