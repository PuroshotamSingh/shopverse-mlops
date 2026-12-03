# ============================================================
# PURPOSE: PIN VERSIONS -- write requirements.txt with the exact
# versions installed in this environment.
# ============================================================
import sys
from importlib.metadata import version

PACKAGES = ["fastapi", "uvicorn", "pydantic", "mlflow", "scikit-learn",
            "pandas", "numpy", "scipy", "skops"]

with open("requirements.txt", "w", encoding="utf-8") as f:
    for package in PACKAGES:
        f.write(f"{package}=={version(package)}\n")

print(open("requirements.txt").read())
print(f"Python {sys.version_info.major}.{sys.version_info.minor} -> use base image python:{sys.version_info.major}.{sys.version_info.minor}-slim")
