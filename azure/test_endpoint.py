"""Call the deployed endpoint over plain HTTPS (what any app would do).

    python azure/test_endpoint.py <scoring_uri> <primary_key>

Get both from Azure ML studio -> Endpoints -> churn-endpoint-ahmed -> Consume.
"""
import json
import sys
import urllib.request
from pathlib import Path

uri, key = sys.argv[1], sys.argv[2]
body = (Path(__file__).parent / "sample_request.json").read_bytes()
req = urllib.request.Request(uri, body, {"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
print(json.loads(urllib.request.urlopen(req).read()))
