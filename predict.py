import joblib
import pandas as pd

# Load Model
model = joblib.load(
    "../models/iris_model.pkl"
)

print("Enter Flower Measurements")

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width: "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width: "))

data = pd.DataFrame([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]], columns=[
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
])

prediction = model.predict(data)

print("\nPredicted Species:")
print(prediction[0])
