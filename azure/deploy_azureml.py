"""OPTIONAL EXTENSION: deploy the final model as a real-time endpoint on Azure ML.

Prerequisites (one time):
    pip install azure-ai-ml azure-identity
    az login                      (Azure CLI)  -- or sign in through the browser prompt
    Fill in SUBSCRIPTION_ID / RESOURCE_GROUP / WORKSPACE below (Azure portal -> your ML workspace -> Overview)

Run from the project root:
    python azure/deploy_azureml.py

What it does:
    1. Packs src/ + score.py into azure/package/       (the code the endpoint runs)
    2. Registers models/final_model.joblib in the workspace Model Registry
    3. Creates an Environment (conda.yml on a Microsoft base image)
    4. Creates a Managed Online Endpoint (key authentication)
    5. Creates a Deployment ("blue") on 1 small VM and sends 100% traffic to it
    6. Sends a test request

!! COST: the VM is billed while the deployment exists. Delete it after the demo:
    python azure/deploy_azureml.py --delete
"""
import json
import shutil
import sys
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.entities import (CodeConfiguration, Environment, ManagedOnlineDeployment,
                                  ManagedOnlineEndpoint, Model)
from azure.identity import DefaultAzureCredential, InteractiveBrowserCredential

SUBSCRIPTION_ID = "7efc0501-2f36-41ca-84e1-0338fa118cc3"
RESOURCE_GROUP = "churn-rg"
WORKSPACE = "churn-ws"

ENDPOINT_NAME = "churn-endpoint-ahmed-02"  # must be unique in the Azure region (add digits if refused)
INSTANCE_TYPE = "Standard_DS2_v2"          # small & cheap. If quota error: Standard_DS3_v2 / Standard_F2s_v2 / Standard_E2s_v3
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def client():
    try:
        cred = DefaultAzureCredential()
        cred.get_token("https://management.azure.com/.default")
    except Exception:
        cred = InteractiveBrowserCredential()
    return MLClient(cred, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE)


def build_package():
    pkg = HERE / "package"
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(ROOT / "src", pkg / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(HERE / "score.py", pkg / "score.py")
    # The endpoint must use the SAME library versions that trained/pickled the model.
    import sklearn, numpy, pandas, scipy, joblib
    text = (HERE / "conda.yml").read_text()
    for key, mod in [("SKLEARN", sklearn), ("NUMPY", numpy), ("PANDAS", pandas),
                     ("SCIPY", scipy), ("JOBLIB", joblib)]:
        text = text.replace(f"{key}_VERSION", mod.__version__)
    (pkg / "conda.yml").write_text(text)
    return pkg


def deploy():
    ml = client()
    pkg = build_package()

    model = ml.models.create_or_update(Model(
        path=str(ROOT / "models" / "final_model.joblib"), name="churn-classifier",
        type="custom_model", description="Customer churn classifier (sklearn pipeline)"))
    print("Registered model:", model.name, "v", model.version)

    env = Environment(name="churn-sklearn-env", conda_file=str(pkg / "conda.yml"),
                      image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest")

    endpoint = ManagedOnlineEndpoint(name=ENDPOINT_NAME, auth_mode="key",
                                     description="Predicts customer churn probability")
    ml.online_endpoints.begin_create_or_update(endpoint).result()
    print("Endpoint ready:", ENDPOINT_NAME)

    deployment = ManagedOnlineDeployment(
        name="blue", endpoint_name=ENDPOINT_NAME, model=model, environment=env,
        code_configuration=CodeConfiguration(code=str(pkg), scoring_script="score.py"),
        instance_type=INSTANCE_TYPE, instance_count=1)
    ml.online_deployments.begin_create_or_update(deployment).result()   # ~10-15 minutes

    endpoint.traffic = {"blue": 100}
    ml.online_endpoints.begin_create_or_update(endpoint).result()

    resp = ml.online_endpoints.invoke(endpoint_name=ENDPOINT_NAME,
                                      request_file=str(HERE / "sample_request.json"))
    print("Test response:", resp)
    ep = ml.online_endpoints.get(ENDPOINT_NAME)
    print("Scoring URI:", ep.scoring_uri)


def delete():
    client().online_endpoints.begin_delete(name=ENDPOINT_NAME).result()
    print("Endpoint deleted (billing stopped).")


if __name__ == "__main__":
    delete() if "--delete" in sys.argv else deploy()
