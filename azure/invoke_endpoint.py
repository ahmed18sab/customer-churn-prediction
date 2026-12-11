"""Call the deployed Azure ML endpoint using your Azure sign-in (no key needed).

Run from the project root:
    python azure/invoke_endpoint.py

It sends the 2 sample customers in sample_request.json and prints the churn prediction for each.
"""
import json
from pathlib import Path

import deploy_azureml as D          # re-uses the sign-in (client()) and settings from the deploy script

D.ENDPOINT_NAME = "churn-endpoint-ahmed-02"   # must match the endpoint you deployed
HERE = Path(__file__).resolve().parent

ml = D.client()
request_file = HERE / "sample_request.json"
customers = json.loads(request_file.read_text())["data"]

raw = ml.online_endpoints.invoke(endpoint_name=D.ENDPOINT_NAME, request_file=str(request_file))
results = json.loads(raw) if isinstance(raw, str) else raw
if isinstance(results, str):          # some versions double-encode the answer
    results = json.loads(results)

print(f"\nEndpoint: {D.ENDPOINT_NAME}\n")
for i, (c, r) in enumerate(zip(customers, results), 1):
    print(f"Customer {i}: age {c['Age']}, {c['Support Calls']} support calls, "
          f"payment delay {c['Payment Delay']} days, {c['Contract Length']} contract")
    print(f"   -> {r['risk_tier']} risk | churn probability {r['churn_probability']:.2%} "
          f"| prediction: {'WILL CHURN' if r['churn_prediction'] else 'will stay'}\n")
