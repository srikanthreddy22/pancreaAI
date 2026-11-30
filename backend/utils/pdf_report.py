"""Professional multi-page healthcare report generator."""

import base64
import io
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

DISCLAIMER = (
    "This report is informational only and is not a medical diagnosis, medical device output, "
    "or treatment recommendation. It must be reviewed with a qualified healthcare professional. "
    "The system does not prescribe medication or provide drug dosages."
)


def _escape_pdf_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(lines: List[str]) -> bytes:
    content_lines = ["BT", "/F1 12 Tf", "50 760 Td"]
    y_position = 760
    for line in lines:
        safe_line = _escape_pdf_text(str(line))
        content_lines.append(f"50 {y_position} Td")
        content_lines.append(f"({safe_line}) Tj")
        y_position -= 18
    content_lines.append("ET")
    content = "\n".join(content_lines) + "\n"

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content.encode('latin-1'))} >>\nstream\n{content}endstream".encode("latin-1"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n"

    xref_start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    pdf += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        pdf += f"{offset:010d} 00000 n \n".encode("latin-1")
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode("latin-1")
    return pdf


def _image(data: str, RLImage, ImageReader, max_width: float, max_height: float):
    if not data:
        return None
    try:
        raw = base64.b64decode(data)
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as source:
            if source.format != "JPEG" or source.width > 1400 or source.height > 1400:
                source = source.convert("RGB")
                source.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                compressed = io.BytesIO()
                source.save(compressed, format="JPEG", quality=82, optimize=True)
                raw = compressed.getvalue()
        source_width, source_height = ImageReader(io.BytesIO(raw)).getSize()
        scale = min(max_width / source_width, max_height / source_height)
        image = RLImage(
            io.BytesIO(raw),
            width=source_width * scale,
            height=source_height * scale,
        )
        image.hAlign = "CENTER"
        return image
    except Exception:
        return None


def _ensure_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _pick(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _append_list(story: List, title: str, items: List[str], section_style, body_style, Paragraph):
    story.append(Paragraph(title, section_style))
    if not items:
        story.append(Paragraph("Not available.", body_style))
        return
    for item in items:
        story.append(Paragraph(f"• {item}", body_style))


def generate_pdf_report(scan_data: Dict, result: Dict, output_path: Optional[str] = None) -> bytes:
    pdf_started = time.perf_counter()
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import HRFlowable, Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        summary = [
            "PancreaAI Clinical Report",
            f"File: {scan_data.get('filename', 'N/A')}",
            f"Scan ID: {scan_data.get('id', 'N/A')}",
            f"Prediction: {result.get('prediction', 'N/A')}",
            f"Confidence: {result.get('confidence_pct', result.get('confidence', 0) * 100):.1f}%",
            f"Risk band: {result.get('risk_level', 'Not calculated')}",
            f"Hospital search radius: {result.get('hospital_search_radius_km', 'Unavailable')} km",
            "Nearest Pancreatic Tumour Specialist Hospitals",
            *[
                f"{hospital.get('name', 'Hospital')} | {hospital.get('address', 'Address unavailable')} | "
                f"{hospital.get('distance_km', 'N/A')} km | {hospital.get('phone', 'Not available')} | "
                f"{hospital.get('rating', 'N/A')} rating | "
                f"{'; '.join(hospital.get('recommendation_reasons') or [])}"
                for hospital in result.get("recommended_hospitals", [])
            ],
            "",
            DISCLAIMER,
        ]
        pdf = _build_minimal_pdf(summary)
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "wb") as handle:
                handle.write(pdf)
        logging.getLogger(__name__).info("PERF stage=PDF Report Generation duration_s=%.4f", time.perf_counter() - pdf_started)
        return pdf

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm,
    )

    styles = getSampleStyleSheet()
    title = ParagraphStyle("ClinicalTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#1a1a2e"), spaceAfter=6)
    section = ParagraphStyle("ClinicalSection", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#E63946"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("ClinicalBody", parent=styles["BodyText"], fontSize=9.5, leading=14, spaceAfter=5)
    small = ParagraphStyle("ClinicalSmall", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    footer = ParagraphStyle("ClinicalFooter", parent=small, alignment=TA_CENTER)

    result = dict(result or {})
    clinical_guidance = result.get("clinical_guidance") or {}
    risk_assessment = result.get("risk_assessment") or {}
    explainability = result.get("explainability") or {}
    confidence_interpretation = result.get("confidence_interpretation") or {}
    rag_sources = result.get("rag_sources") or []
    hospitals = result.get("recommended_hospitals") or []

    prediction = result.get("prediction", "N/A")
    confidence = float(result.get("confidence_pct", float(result.get("confidence", 0)) * 100))
    risk = result.get("risk_level") or risk_assessment.get("risk_level") or "Not calculated"
    hospital_search_warning = result.get("hospital_search_warning") or (hospitals[0].get("search_warning") if hospitals else None)
    hospital_search_radius_km = (
        result.get("hospital_search_radius_km")
        or clinical_guidance.get("hospital_search_radius_km")
        or max((int(hospital.get("search_radius_km", 0) or 0) for hospital in hospitals), default=0)
    )

    summary_table = Table(
        [
            ["Report date", datetime.now().strftime("%B %d, %Y at %H:%M UTC")],
            ["File", scan_data.get("filename", "N/A")],
            ["Scan ID", str(scan_data.get("id", "N/A"))],
            ["Processing time", f"{result.get('elapsed_s', 0)} seconds"],
            ["Diagnosis label", prediction],
            ["Confidence", f"{confidence:.1f}%"],
            ["Risk band", risk],
            ["Hospital search radius", f"{hospital_search_radius_km} km" if hospital_search_radius_km else "GPS coordinates unavailable"],
        ],
        colWidths=[5 * cm, 11 * cm],
        style=TableStyle([
            ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#dddddd")),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
        ]),
    )

    measurements_table = Table(
        [
            ["Tumour pixels", str(result.get("tumour_pixels", 0))],
            ["Estimated area", f"{result.get('area_mm2', 0)} mm²"],
            ["ROI coverage", f"{result.get('coverage_pct', 0)}%"],
            ["Bounding box", str(result.get("bbox") or "N/A")],
        ],
        colWidths=[5 * cm, 11 * cm],
        style=TableStyle([
            ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#dddddd")),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#f8f9fa"), colors.white]),
        ]),
    )

    story = [
        Paragraph("PancreaAI", title),
        Paragraph("AI-Powered Pancreatic Tumour Analysis & Clinical Decision Support", small),
        HRFlowable(width="100%", thickness=2, color=colors.HexColor("#E63946")),
        Spacer(1, .35 * cm),
        Paragraph("1. Scan Summary & AI Interpretation", section),
        summary_table,
        Spacer(1, .15 * cm),
        Paragraph(f"Hospital search warning: {hospital_search_warning}", body) if hospital_search_warning else Spacer(1, .01 * cm),
        Spacer(1, .25 * cm),
        Paragraph("Model measurements", section),
        measurements_table,
    ]

    story.append(Paragraph("Confidence interpretation", section))
    confidence_status = confidence_interpretation.get("status") or "Not available"
    confidence_explanation = confidence_interpretation.get("explanation") or "No confidence interpretation available."
    confidence_recommendation = confidence_interpretation.get("recommendation") or "Consult a qualified healthcare professional."
    story.append(Paragraph(f"Status: {confidence_status}", body))
    story.append(Paragraph(confidence_explanation, body))
    story.append(Paragraph(confidence_recommendation, body))

    story.append(Paragraph("Clinical guidance", section))
    case_summary = _pick(
        clinical_guidance.get("case_summary"),
        result.get("ai_summary"),
        "No clinical summary available.",
    )
    risk_interpretation = _pick(
        clinical_guidance.get("risk_interpretation"),
        result.get("risk_interpretation"),
        "No risk interpretation available.",
    )
    story.append(Paragraph(case_summary, body))
    story.append(Paragraph(risk_interpretation, body))

    _append_list(
        story,
        "Next steps",
        _ensure_list(_pick(clinical_guidance.get("next_steps"), result.get("next_steps"))) or [
            "Discuss the complete scan and this report with a qualified clinician.",
            "Provide relevant history, symptoms, prior scans, and laboratory results for professional review.",
        ],
        section,
        body,
        Paragraph,
    )
    _append_list(
        story,
        "Lifestyle precautions",
        _ensure_list(_pick(clinical_guidance.get("lifestyle_precautions"), result.get("precautions"))) or [
            "Avoid tobacco and limit alcohol where medically appropriate.",
            "Consult a qualified clinician before changing prescribed treatment, activity, or diet.",
        ],
        section,
        body,
        Paragraph,
    )
    _append_list(
        story,
        "Dietary suggestions",
        _ensure_list(_pick(clinical_guidance.get("dietary_suggestions"), result.get("dietary_suggestions"))) or [
            "Maintain balanced nutrition and hydration if medically appropriate.",
            "Ask a qualified clinician or dietitian before making dietary changes.",
        ],
        section,
        body,
        Paragraph,
    )
    _append_list(
        story,
        "Follow-up guidance",
        _ensure_list(_pick(clinical_guidance.get("follow_up_recommendations"), result.get("follow_up_recommendations"), result.get("follow_up_guidance"))) or [
            "Arrange timely follow-up with a qualified healthcare professional to interpret the scan and determine appropriate next steps.",
        ],
        section,
        body,
        Paragraph,
    )

    story.append(Paragraph("Risk assessment", section))
    story.append(Paragraph(
        risk_assessment.get("explanation")
        or result.get("risk_interpretation")
        or f"The screening confidence falls in the {risk} band. This is not a clinical diagnosis or a determination of medical risk.",
        body,
    ))
    _append_list(
        story,
        "Risk drivers",
        _ensure_list(risk_assessment.get("drivers")) or ["Model confidence and image-derived features require professional interpretation."],
        section,
        body,
        Paragraph,
    )

    story.append(Paragraph("Explainable AI", section))
    story.append(Paragraph(explainability.get("summary") or "No explainability summary available.", body))
    _append_list(story, "Interpretation notes", _ensure_list(explainability.get("notes")), section, body, Paragraph)

    story.append(Paragraph("Evidence sources used", section))
    if rag_sources:
        for source in rag_sources:
            story.append(Paragraph(f"Source: {source.get('source', 'Medical evidence')}", body))
            if source.get("path"):
                story.append(Paragraph(f"Path: {source.get('path')}", small))
            if source.get("excerpt"):
                story.append(Paragraph(source.get("excerpt"), small))
            story.append(Spacer(1, .1 * cm))
    else:
        story.append(Paragraph("No evidence sources were recorded for this scan.", body))

    story.extend([
        PageBreak(),
        Paragraph("2. Image Review", title),
        Paragraph("Visuals produced by the existing analysis pipeline", small),
        Spacer(1, .25 * cm),
    ])

    for label, encoded in [
        ("Original CT Image", result.get("original_b64")),
        ("Bounding Box Visualisation", result.get("bbox_b64")),
        ("Tumour Segmentation Mask", result.get("seg_b64")),
        ("Grad-CAM / Feature Heatmap", result.get("heatmap_b64")),
    ]:
        story.append(Paragraph(label, section))
        image = _image(encoded, RLImage, ImageReader, max_width=16.5 * cm, max_height=18.5 * cm)
        if image:
            story.append(image)
        else:
            story.append(Paragraph("Visual not available for this stored scan.", small))
        story.append(Spacer(1, .15 * cm))

    story.extend([
        PageBreak(),
        Paragraph("3. Nearest Pancreatic Tumour Specialist Hospitals", title),
        Paragraph(f"Live location-based search radius: {hospital_search_radius_km} km. Hospitals are ranked using specialty relevance (50%), rating (20%), review count (15%), and distance (15%). Verify availability and suitability independently.", small) if hospital_search_radius_km else Paragraph("Live hospital search was not run because GPS coordinates were unavailable.", small),
        Paragraph(hospital_search_warning, body) if hospital_search_warning else Spacer(1, .01 * cm),
        Spacer(1, .25 * cm),
    ])

    rows = [["Hospital", "Address", "Distance", "Contact", "Rating", "Reason for Recommendation"]]
    for hospital in hospitals:
        reasons = hospital.get("recommendation_reasons") or []
        rows.append([
            hospital.get("name", ""),
            hospital.get("address", "Address unavailable"),
            f"{hospital.get('distance_km', '')} km",
            hospital.get("phone", "Not available"),
            f"{hospital.get('rating', '')} / 5 ({hospital.get('review_count', 0)} reviews)",
            "<br/>".join(reasons) or hospital.get("selection_reason", "Suitable for Pancreatic Tumour Evaluation"),
        ])

    rows = [[Paragraph(str(cell), small) for cell in row] for row in rows]
    story.append(
        Table(
            rows,
            repeatRows=1,
            colWidths=[2.5 * cm, 4.0 * cm, 1.6 * cm, 2.1 * cm, 2.0 * cm, 5.0 * cm],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#dddddd")),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]),
        )
    )

    story.extend([
        PageBreak(),
        Paragraph("4. Safety, Model Information, and Metadata", title),
        Paragraph(DISCLAIMER, body),
        Paragraph("Model information", section),
        Paragraph(
            "CNN classifier: ResNet-18 checkpoint when available<br/>"
            "Localisation: Swin Transformer checkpoint when available<br/>"
            "Segmentation: nnU-Net checkpoint when available<br/>"
            "Retrieval: local medical guidance documents, with optional Sentence Transformers + FAISS index<br/>"
            "Language model: optional provider configured by deployment; offline-safe fallback otherwise",
            body,
        ),
        Paragraph("System metadata", section),
        Paragraph(
            f"Guidance provider: {result.get('llm_provider', 'unknown')}<br/>"
            f"Generated: {datetime.now().isoformat()}<br/>"
            "This system is a research tool and is not a medical device.",
            body,
        ),
        Spacer(1, 1 * cm),
        HRFlowable(width="100%", thickness=.5, color=colors.HexColor("#cccccc")),
        Spacer(1, .2 * cm),
        Paragraph(DISCLAIMER, footer),
    ])

    document.build(story)
    pdf = buffer.getvalue()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as handle:
            handle.write(pdf)

    logging.getLogger(__name__).info("PERF stage=PDF Report Generation duration_s=%.4f", time.perf_counter() - pdf_started)
    return pdf
