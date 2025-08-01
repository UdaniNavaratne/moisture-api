from flask import Flask, request, jsonify
import boto3
import pickle
import io
import json
import datetime
import numpy as np
import pandas as pd
from your_existing_script import (
    analyze_fft_percentiles_s3,
    predict_avg_fft_across_files,
    write_csv_to_s3,
    read_acoustic_data_from_csv
)

app = Flask(__name__)

# Load model
with open("rf_model.pkl", "rb") as f:
    clf = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# AWS session
session = boto3.Session(
    aws_access_key_id="AKIA...",
    aws_secret_access_key="iPSy...",
    region_name="us-east-1"
)
s3 = session.client('s3')
bucket = "esp32-s3-sri-lanka-data"

@app.route("/predict", methods=["POST"])
def predict_handler():
    data = request.json
    farm = data.get("farm")
    tree_id = data.get("tree_id")

    input_prefix = f"RGSensor/{farm}/{tree_id}/"
    output_prefix = f"transpiration_outputs/{farm}/"

    # 1. Get list of 20 CSVs
    response = s3.list_objects_v2(Bucket=bucket, Prefix=input_prefix)
    csv_keys = [obj['Key'] for obj in response.get('Contents', []) if obj['Key'].endswith('.csv')]

    if len(csv_keys) < 20:
        return jsonify({"error": "Not enough files"}), 400

    # 2. Run FFT
    for key in csv_keys:
        analyze_fft_percentiles_s3(s3, bucket, key, output_prefix)

    # 3. Get FFT keys
    fft_prefix = f"{output_prefix}{tree_id}_FFT_Output/"
    response = s3.list_objects_v2(Bucket=bucket, Prefix=fft_prefix)
    fft_keys = [obj['Key'] for obj in response.get('Contents', []) if obj['Key'].endswith('.csv')]

    # 4. Predict
    prediction = predict_avg_fft_across_files(s3, bucket, fft_keys, clf, le)

    # 5. Save result
    result_key = f"PredictionResults/{farm}/{tree_id}/prediction.json"
    result_body = json.dumps({
        "tree_id": tree_id,
        "prediction": prediction,
        "timestamp": datetime.datetime.utcnow().isoformat()
    })
    s3.put_object(Bucket=bucket, Key=result_key, Body=result_body, ContentType="application/json")

    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True)
