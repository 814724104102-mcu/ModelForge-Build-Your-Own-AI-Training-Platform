import json
from html import escape
from importlib.metadata import packages_distributions, version
from io import BytesIO
from pathlib import Path
from textwrap import wrap
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import Response
from reportlab.pdfgen.canvas import Canvas

from .exports import portable_files


def render(fmt, r, v, d, p, artifact):
    rep = r.report
    sections = {
        "Project": f"{p.name} / {d.name} · {v.rows} rows · {len(v.columns)} columns",
        "Experiment": f"{r.id} · {r.created} · {rep['winner']}",
        "Configuration": json.dumps(r.config),
        "Validation": "\n".join(
            f"{item['algorithm']}   {item['score']:.5f} ± {item['std']:.5f}   {item['seconds']:.3f}s   {item['params']}"
            for item in rep["leaderboard"]
        ),
        "Held-out test": json.dumps(rep["test"]),
        "Permutation importance": "\n".join(
            f"{i['feature']}   {i['importance']:.6f}" for i in rep["importance"]
        ),
        "Limitations": "Permutation measures model sensitivity, not causation. Validate on representative new data before release. Inspect potential leakage and weak subgroups.",
        "Deployment": f"Enable the model and use X-API-Key with POST /api/v1/models/{r.id}/predict.",
    }
    html = (
        '<!doctype html><meta charset="utf-8"><title>ModelForge report</title><style>body{font:16px/1.6 system-ui;color:#17234a;margin:6% auto;max-width:880px}p{white-space:pre-wrap;overflow-wrap:anywhere}h2{color:#5544ba}</style><h1>ModelForge AI · Evaluation</h1>'
        + "".join(
            f"<h2>{title}</h2><p>{escape(value)}</p>"
            for title, value in sections.items()
        )
    )
    buf = BytesIO()
    pdf = Canvas(buf)
    y = 780
    for title, value in sections.items():
        if y < 90:
            pdf.showPage()
            y = 780
        pdf.setFillColorRGB(0.26, 0.23, 0.75)
        pdf.setFont("Helvetica-Bold", 15)
        pdf.drawString(44, y, title)
        y -= 20
        for paragraph in value.splitlines():
            for line in wrap(paragraph, 88):
                if y < 55:
                    pdf.showPage()
                    y = 780
                pdf.setFillColorRGB(0.1, 0.15, 0.3)
                pdf.setFont("Courier", 9)
                pdf.drawString(44, y, line)
                y -= 13
        y -= 16
    pdf.save()
    content = buf.getvalue()
    mime = "application/pdf"
    if fmt == "html":
        content = html.encode()
        mime = "text/html"
    if fmt == "bundle":
        from ml_engine import engine

        output = BytesIO()
        with ZipFile(output, "w", ZIP_DEFLATED) as z:
            payload = artifact(r)
            z.writestr("model.joblib", payload)
            for name, converted in portable_files(payload, rep, r.checksum).items():
                z.writestr(name, converted)
            z.writestr("report.html", html)
            z.writestr("report.pdf", content)
            z.writestr(
                "metadata.json",
                json.dumps(
                    {"config": r.config, "report": rep, "checksum": r.checksum},
                    indent=2,
                ),
            )
            z.writestr(
                "example.json",
                json.dumps([{x["name"]: x["example"] for x in rep["schema"]}]),
            )
            z.write(Path(engine.__file__), "ml_engine/engine.py")
            neural = Path(engine.__file__).with_name("neural.py")
            if neural.exists():
                z.write(neural, "ml_engine/neural.py")
            extras = {
                "lightgbm": ["lightgbm"],
                "catboost": ["catboost"],
                "xgboost": [
                    "xgboost-cpu"
                    if "xgboost-cpu" in packages_distributions().get("xgboost", [])
                    else "xgboost"
                ],
                "torch": ["torch"],
            }
            z.writestr(
                "predict.py",
                """import hashlib,json,sys,joblib
from ml_engine.engine import predict
from pathlib import Path
if hashlib.sha256(Path('model.joblib').read_bytes()).hexdigest()!=json.loads(Path('metadata.json').read_text())['checksum']:
    raise ValueError('Checksum mismatch')
print(json.dumps(predict(joblib.load('model.joblib'),json.load(sys.stdin))))
""",
            )
            z.writestr(
                "requirements.txt",
                "\n".join(
                    f"{lib}=={version(lib)}"
                    for lib in [
                        "numpy",
                        "pandas",
                        "scipy",
                        "scikit-learn",
                        "joblib",
                        "optuna",
                        "threadpoolctl",
                        *extras.get(rep["winner"], []),
                    ]
                ),
            )
            z.writestr(
                "README.md",
                "Use Python 3.12. Only load your own trusted bundle. Run pip install -r requirements.txt then python predict.py < example.json.\n"
                "Optional verified outputs are described in conversion.json when present. ONNX takes one float32 matrix ordered by features with NaN for missing values. "
                "For state_dict.pt, use the trusted preprocessor.joblib, then a float32 Linear/ReLU/Linear network with network.json dimensions. Use softmax and class order for classification or multiply by scale and add mean for regression.",
            )
            z.writestr(
                "Dockerfile",
                'FROM python:3.12-slim\nWORKDIR /model\nCOPY . .\nRUN apt-get update && apt-get install -y libgomp1 && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt\nCMD ["python","predict.py"]\n',
            )
        content = output.getvalue()
        mime = "application/zip"
        fmt = "zip"
    return Response(
        content,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="model-{r.id}.{fmt}"'},
    )
