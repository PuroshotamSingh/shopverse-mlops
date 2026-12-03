# ============================================================
# PURPOSE: SERIALIZE -- copy the @production model from the
# registry into the folder model/ (MLflow model format).
# ============================================================
import json, shutil
import mlflow

MODEL_NAME = "shopverse-churn-model"
TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]   # same list as ML6
mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = mlflow.MlflowClient()

version = client.get_model_version_by_alias(MODEL_NAME, "production")
pipeline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@production")

shutil.rmtree("model", ignore_errors=True)            # save_model needs an empty location
mlflow.sklearn.save_model(pipeline, "model",          # writes MLmodel, model.skops, requirements.txt ...
                          skops_trusted_types=TRUSTED_TYPES)

info = {"name": MODEL_NAME, "alias": "production", "version": version.version}
with open("model/model_info.json", "w") as f:
    json.dump(info, f, indent=2)
print("Saved model/ ->", info)
