
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

with open("rainfall_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    submitted = {}

    if request.method == "POST":

        input_data = {}

        for col in model["feature_columns"]:
            value = request.form.get(col, "").strip()
            submitted[col] = value

            if col in model["numerical_columns"]:
                try:
                    input_data[col] = float(value) if value else np.nan
                except ValueError:
                    input_data[col] = np.nan
            else:
                input_data[col] = value if value else None

        input_df = pd.DataFrame(
            [input_data],
            columns=model["feature_columns"]
        )

        for col in model["numerical_columns"]:
            input_df[col] = pd.to_numeric(
                input_df[col], errors="coerce"
            )
            input_df[col] = input_df[col].fillna(
                model["medians"][col]
            )

        for col in model["categorical_columns"]:
            input_df[col] = input_df[col].fillna(
                model["modes"][col]
            ).astype(str)

        input_encoded = pd.get_dummies(
            input_df,
            columns=model["categorical_columns"],
            dtype=np.float32
        )

        input_encoded = input_encoded.reindex(
            columns=model["encoded_columns"],
            fill_value=0
        )

        input_array = input_encoded.to_numpy(dtype=np.float32)

        input_array = (
            input_array - model["means"]
        ) / model["stds"]

        score = np.clip(
            input_array @ model["weights"] + model["bias"],
            -30, 30
        )

        probability = float(
            1 / (1 + np.exp(-score[0]))
        ) * 100

        result = (
            "Rain Tomorrow"
            if probability >= 50
            else "No Rain Tomorrow"
        )

    return render_template(
        "index.html",
        result=result,
        probability=probability,
        submitted=submitted
    )


if __name__ == "__main__":
    app.run(debug=False)
