"""Create a PDF report using actual metrics produced by src.train."""
from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Preformatted
)

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "reports" / "metrics.json"
OUTPUT = ROOT / "reports" / "Payment_Gateway_SLA_MLOps_Report.pdf"

def build():
    if not METRICS.exists():
        raise SystemExit("Run `python -m src.train` first; reports/metrics.json is missing.")
    data = json.loads(METRICS.read_text())
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="MainTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"), fontSize=19, leading=24,
    ))
    story = [
        Paragraph("Predicting Service-Level Breaches in a Digital Payment Gateway", styles["MainTitle"]),
        Paragraph("Set 11 — End-to-End MLOps Examination Report", styles["Heading2"]),
        Spacer(1, 10),
        Paragraph("<b>Objective.</b> Predict whether a coming five-minute interval will experience an SLA breach using eight operational inputs.", styles["BodyText"]),
        Spacer(1, 8),
        Paragraph("1. Architecture", styles["Heading1"]),
        Preformatted(
            "Synthetic V1/V2 data → versioned 60/20/20 splits → feature engineering\n"
            "→ training-only preprocessing → model experiments / MLflow\n"
            "→ validation-based selection → locked test evaluation\n"
            "→ Prefect orchestration → FastAPI serving → GitHub Actions CI",
            styles["Code"],
        ),
        Paragraph("2. Dataset and target", styles["Heading1"]),
        Paragraph(
            "V1 contains 800 normal-operation rows (seed 42); V2 contains 400 changed-condition rows (seed 43). "
            "V2 samples normalized requests, pending requests, latency and retry rate from U(0.25, 1), "
            "while other normalized inputs retain U(0, 1) and promotion uses Bernoulli(0.5). "
            "The label is generated from the specified risk score plus independent N(0, 0.09²) noise, "
            "with threshold 0.55. The identifier is excluded from model inputs.",
            styles["BodyText"],
        ),
        Paragraph("3. Feature engineering", styles["Heading1"]),
        Paragraph(
            "Three deterministic features are reused by training, batch prediction and API inference: "
            "request-latency interaction, retry-pending interaction and capacity per request. "
            "Two feature sets are compared: eight raw features and eight raw plus three engineered features.",
            styles["BodyText"],
        ),
        Paragraph("4. Model experiments and validation selection", styles["Heading1"]),
    ]
    rows = [["Feature set", "Algorithm", "Macro F1", "Precision", "Recall", "Accuracy"]]
    for item in data["validation_experiments"]:
        rows.append([
            item["feature_set"], item["model"],
            f'{item["macro_f1"]:.4f}', f'{item["precision"]:.4f}',
            f'{item["recall"]:.4f}', f'{item["accuracy"]:.4f}',
        ])
    table = Table(rows, repeatRows=1, colWidths=[3.3*cm, 3.2*cm, 1.7*cm, 1.7*cm, 1.7*cm, 1.7*cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
        ("FONTSIZE", (0,0), (-1,-1), 7),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#EEF3F8")]),
    ]))
    story += [
        table, Spacer(1, 8),
        Paragraph(
            f'<b>Selected model:</b> {data["selected_model"]["model_name"]} '
            f'with feature set {data["selected_model"]["feature_set"]}. '
            f'Validation macro F1 = {data["selected_validation_metrics"]["macro_f1"]:.4f}. '
            'Selection was based on validation macro F1 only.',
            styles["BodyText"],
        ),
        Paragraph("5. Locked test performance", styles["Heading1"]),
    ]
    for heading, key in [
        ("Selected model", "selected_test_metrics"),
        ("Logistic Regression baseline", "logistic_regression_baseline_test_metrics"),
    ]:
        story.append(Paragraph(heading, styles["Heading2"]))
        rows = [["Test set", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion matrix"]]
        for version in ("V1", "V2", "POOLED"):
            m = data[key][version]
            rows.append([
                version, f'{m["macro_f1"]:.4f}', f'{m["precision"]:.4f}',
                f'{m["recall"]:.4f}', f'{m["accuracy"]:.4f}',
                str(m["confusion_matrix"]),
            ])
        t = Table(rows, repeatRows=1, colWidths=[2.1*cm, 1.8*cm, 1.8*cm, 1.8*cm, 1.8*cm, 5.2*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#315A7D")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
            ("FONTSIZE", (0,0), (-1,-1), 7),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ]))
        story += [t, Spacer(1, 8)]
    story += [
        Paragraph("6. Workflow automation, CI and serving", styles["Heading1"]),
        Paragraph(
            "Prefect orchestrates dataset generation, splitting and model training. GitHub Actions installs "
            "dependencies, generates data, trains the model and runs API tests. FastAPI exposes /health and /predict. "
            "Pydantic validation rejects negative request rates and CPU values outside 10–100%. "
            "The API returns either 'SLA Breach Risk' or 'Service Stable' with a predicted class and, where available, "
            "breach probability.",
            styles["BodyText"],
        ),
        Paragraph("7. Reproducibility and limitations", styles["Heading1"]),
        Paragraph(
            "The data generator and split seed are fixed, feature transformations are deterministic, and the fitted "
            "preprocessing/model pipeline is serialized for inference. This is a synthetic educational benchmark; "
            "its scores should not be interpreted as measured performance on a live payment gateway. "
            "API request/response screenshots and GitHub Actions evidence should be added by the candidate.",
            styles["BodyText"],
        ),
    ]
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=1.5*cm,
                            leftMargin=1.5*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
    doc.build(story)
    print(f"PDF report created: {OUTPUT}")

if __name__ == "__main__":
    build()
