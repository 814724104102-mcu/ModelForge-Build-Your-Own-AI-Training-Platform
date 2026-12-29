# Model bundle formats

Use the ZIP download for a completed run. Keep it private. The pipeline and its metadata may contain training-derived values. Only load trusted bundles from a protected application. A checksum detects corruption but cannot authenticate an attacker-controlled ZIP.

The canonical artifact is model.joblib with fitted preprocessing. The archive contains example input, the prediction CLI, dependency versions, metadata, HTML/PDF reports and a Dockerfile. Run the CLI as described in its README. Linux CPU PyTorch packages may require the official CPU wheel index.

Additional files appear automatically only when the winning model is eligible and conversion passes parity checks. Look for conversion.json, which lists input order, output checksums, verification sample count and tolerances. If conversion fails or the winner is unsupported, the canonical bundle remains available. The server never accepts uploaded model files for conversion.

## ONNX

Supported candidates include numeric scikit-learn linear, tree, forest, boosting, SVM, nearest-neighbor, naive Bayes and MLP pipelines where skl2onnx can preserve the fitted transformations. Categorical, ensemble-wrapper and optional external estimators use the canonical format. Use the column order in conversion.json and represent missing numbers using NaN. For example, with onnxruntime, pandas and NumPy installed:

```python
import json
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort

columns = json.loads(Path("conversion.json").read_text())["features"]
records = json.loads(Path("example.json").read_text())
matrix = pd.DataFrame(records, columns=columns).to_numpy(dtype=np.float32)
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
outputs = session.run(None, {session.get_inputs()[0].name: matrix})
print(outputs[0].reshape(-1))
```

Classifier probabilities, where supported, are in the second output in class order. Regression predictions are flattened above.

## PyTorch

For a torch winner, state_dict.pt contains the trained weights, network.json defines the dimensions and output mapping, and preprocessor.joblib contains the fitted feature transformation. From a trusted extracted bundle:

```python
import json
from pathlib import Path
import joblib
import pandas as pd
import torch
from torch import nn
from ml_engine.engine import _prepare

config = json.loads(Path("network.json").read_text())
columns = json.loads(Path("conversion.json").read_text())["features"]
records = json.loads(Path("example.json").read_text())
prep = joblib.load("preprocessor.joblib")
source = prep if hasattr(prep, "transformers_") else prep[0]
frame = _prepare(pd.DataFrame(records, columns=columns), source.transformers_[0][2])
width, hidden, outputs = config["dimensions"]
model = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, outputs))
model.load_state_dict(torch.load("state_dict.pt", map_location="cpu", weights_only=True))
model.eval()
with torch.no_grad():
    scores = model(torch.as_tensor(prep.transform(frame), dtype=torch.float32))
    if config["classes"] is not None:
        print([config["classes"][i] for i in scores.argmax(1).tolist()])
    else:
        print(scores.ravel() * config["scale"] + config["mean"])
```

## Verification scope

The export checks the server-side checksum and compares the converted graph or restored CPU network with 34 deterministic probes based on the example, all-missing input and numeric perturbations. Labels must agree exactly. Available probabilities and regression values use relative tolerance 0.0001 and absolute tolerance 0.00001. This is a bounded smoke test. Recheck domain-specific edge cases and deployment hardware before serving traffic.

