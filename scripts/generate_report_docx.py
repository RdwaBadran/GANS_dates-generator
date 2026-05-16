"""Generate a concise assignment report template as a DOCX file."""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ACCENT = RGBColor(28, 84, 126)
LIGHT_FILL = "EAF2F8"


def set_cell_shading(cell, fill: str) -> None:
    """Apply a solid background fill to a table cell."""

    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.add_run(text)


def build_document() -> Document:
    """Create the report document."""

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Assignment_1_your_name_your_id")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = ACCENT

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("Conditional Date Generation from Calendar Constraints")
    subtitle_run.italic = True
    subtitle_run.font.size = Pt(11)

    callout = document.add_table(rows=1, cols=1)
    callout.autofit = True
    set_cell_shading(callout.cell(0, 0), LIGHT_FILL)
    callout.cell(0, 0).text = (
        "Replace your_name and your_id, then update the highlighted placeholders after training. "
        "Keep the final report within five pages by compressing figures and removing unused notes."
    )

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("1. Problem Formulation")
    document.add_paragraph(
        "I model the task as conditional generation over the fixed date universe from 1-1-1800 to "
        "31-12-2200. Each sample contains four conditions "
        "(weekday, month, leap-year flag, decade) and one valid target date."
    )
    document.add_paragraph(
        "The output date is represented as a normalized continuous vector "
        "[(day-1)/30, (month-1)/11, (year-1800)/400]. During inference, raw model outputs are "
        "projected to the nearest valid calendar date that satisfies all requested constraints."
    )

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("2. Tokenization and Data Pipeline")
    add_bullet(document, "Input encoding: one-hot vector of size 62 (7 weekdays + 12 months + 2 leap flags + 41 decades).")
    add_bullet(document, "Target encoding: 3D normalized date vector.")
    add_bullet(document, "Split strategy: deterministic train/validation/test split with a fixed random seed.")
    add_bullet(document, "Post-processing: nearest valid-date projection guarantees calendar-valid outputs.")

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("3. Implemented Models")
    table = document.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    headers = ("Model", "Why it fits the task", "Category")
    for index, header in enumerate(headers):
        cell = table.cell(0, index)
        cell.text = header
        set_cell_shading(cell, "D6EAF8")
    rows = [
        ("Conditional VAE", "Latent-variable generator conditioned on calendar constraints.", "Course"),
        ("Conditional GAN", "Adversarial generator that learns plausible date vectors from noise.", "Course"),
        ("Conditional MDN", "Models a multi-modal distribution using a Gaussian mixture.", "Outside course"),
        ("Conditional Diffusion MLP", "Iteratively denoises a latent date vector conditioned on the input.", "Outside course"),
    ]
    for model_name, reason, category in rows:
        row = table.add_row().cells
        row[0].text = model_name
        row[1].text = reason
        row[2].text = category

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("4. Training Objective and Evaluation")
    add_bullet(document, "CVAE loss: reconstruction MSE + KL divergence.")
    add_bullet(document, "GAN loss: binary cross-entropy for generator and discriminator.")
    add_bullet(document, "MDN loss: negative log-likelihood of the target vector under a learned Gaussian mixture.")
    add_bullet(document, "Diffusion loss: mean squared error between true noise and predicted noise.")
    add_bullet(document, "Primary evaluation signal: constraint satisfaction rate after generation.")
    add_bullet(document, "Secondary signals: mean distance to the labeled example, unique generation ratio, and exact-match rate.")

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("5. Results Summary")
    document.add_paragraph(
        "Insert one compact loss figure and one compact qualitative prediction table here. "
        "A recommended presentation is shown below."
    )
    results_table = document.add_table(rows=1, cols=4)
    results_table.style = "Light List Accent 1"
    result_headers = ("Model", "Constraint pass rate", "Mean label distance", "Notes")
    for index, header in enumerate(result_headers):
        cell = results_table.cell(0, index)
        cell.text = header
        set_cell_shading(cell, "D6EAF8")
    placeholders = [
        ("CVAE", "[fill after training]", "[fill after training]", "Stable baseline, interpretable latent space."),
        ("CGAN", "[fill after training]", "[fill after training]", "Can generate sharper modes but may be less stable."),
        ("MDN", "[fill after training]", "[fill after training]", "Usually strong when the output space is multi-modal."),
        ("Diffusion", "[fill after training]", "[fill after training]", "Often more robust but slower at inference."),
    ]
    for row_values in placeholders:
        row = results_table.add_row().cells
        for index, value in enumerate(row_values):
            row[index].text = value

    heading = document.add_paragraph()
    heading.style = "Heading 1"
    heading.add_run("6. Reflection")
    add_bullet(document, "Discuss which model satisfied the constraints most reliably.")
    add_bullet(document, "Mention at least one failure mode, such as collapse toward frequent days or weak year diversity.")
    add_bullet(document, "Explain why projection helps the assignment metric while still preserving a neural generator.")
    add_bullet(document, "If time permits, mention future improvements such as class-balanced sampling or sequence-based outputs.")

    document.add_paragraph(
        "Recommended appendix snippet: include 3-5 generated examples and 1-2 failure cases with a short explanation."
    )

    return document


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the assignment report DOCX.")
    parser.add_argument(
        "--output",
        default="Assignment_1_your_name_your_id.docx",
        help="Path to the generated DOCX file.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    document = build_document()
    document.save(output_path)
    print(f"Saved report template to {output_path}")


if __name__ == "__main__":
    main()
