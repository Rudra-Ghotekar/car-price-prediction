import joblib
import numpy as np
from django.shortcuts import render

model = joblib.load("predict/carmodel.pkl")
scaler = joblib.load("predict/scaler.pkl")
encoders = joblib.load("predict/encoders.pkl")
columns = joblib.load("predict/columns.pkl")


def home(request):
    price = None

    if request.method == "POST":
        data = {}

        # numeric
        data["year"] = int(request.POST["year"])
        data["kilometers"] = int(request.POST["kilometers"])

        accidental_value = request.POST.get("accidental", "0")
        data["accidental"] = 1 if accidental_value == "1" else 0

        # categorical
        for col in ["brand", "model_name", "transmission", "fuel_type", "owner"]:
            value = request.POST[col]
            le = encoders[col]

            if value in le.classes_:
                data[col] = le.transform([value])[0]
            else:
                data[col] = 0

        # correct order
        input_data = [data[col] for col in columns]
        input_array = np.array([input_data])

        # scale
        input_scaled = scaler.transform(input_array)

        # predict
        prediction = model.predict(input_scaled)

        price = int(prediction[0])

    return render(request, "home.html", {"price": price})