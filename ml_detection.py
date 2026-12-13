import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(df):

    features = df[["amount"]]

    model = IsolationForest(
        contamination=0.2,
        random_state=42
    )

    model.fit(features)

    predictions = model.predict(features)

    df["ML_Result"] = predictions

    print("\nFRAUDNET - MACHINE LEARNING RESULTS")

    for index, row in df.iterrows():

        if row["ML_Result"] == -1:
            print(
                "Suspicious Transaction:",
                row["sender"],
                "->",
                row["receiver"],
                "| Amount:",
                row["amount"]
            )

        else:
            print(
                "Normal Transaction:",
                row["sender"],
                "->",
                row["receiver"]
            )

    return df