"""Word document generation with python-docx.

Three documents are produced from the confirmed data and validated clauses:
the will draft, an asset distribution summary and an execution checklist.
No LLM call happens here, which is what keeps generation well under 5 seconds.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date
from typing import Dict, List

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

from . import APP_NAME, DISCLAIMER
from .clauses import describe_asset
from .schema import ASSET_CATEGORY_LABELS, FAMILY_TYPE_LABELS, ClauseSet, WillData

NAVY = RGBColor(0x1B, 0x2A, 0x41)
GREY = RGBColor(0x55, 0x5B, 0x66)
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _new_document(title: str, subtitle: str = "") -> Document:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
    for name in ("Heading 1", "Heading 2", "Title"):
        style = doc.styles[name]
        style.font.name = "Georgia"
        style.font.color.rgb = NAVY
        style.element.rPr.rFonts.set(qn("w:eastAsia"), "Georgia")
    heading = doc.add_paragraph(title.upper(), style="Title")
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if subtitle:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(subtitle)
        run.italic = True
        run.font.color.rgb = GREY
    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run(f"Draft prepared with {APP_NAME}. {DISCLAIMER}")
    run.font.size = Pt(8)
    run.font.color.rgb = GREY
    return doc


def _shade(cell, hex_fill: str):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_fill)
    cell._tc.get_or_add_tcPr().append(shading)


def _table(doc: Document, headers: List[str], rows: List[List[str]]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _shade(cell, "1B2A41")
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
    doc.add_paragraph()
    return table


def _to_bytes(doc: Document) -> bytes:
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _rupees(value) -> str:
    return f"Rs {value:,.0f}" if value else "Not stated"


def build_will(w: WillData, clause_set: ClauseSet, retrieved: List[Dict]) -> bytes:
    doc = _new_document("Last Will and Testament", f"of {w.testator_name}")
    for number, clause in enumerate(clause_set.clauses, 1):
        if clause.clause_id == "CL-ATTESTATION":
            continue
        doc.add_heading(f"{number}. {clause.heading}", level=2)
        doc.add_paragraph(clause.text).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    if w.assets:
        doc.add_heading("Schedule of assets", level=2)
        _table(doc, ["No.", "Asset", "Type", "Identifier"], [
            [i, a.description, ASSET_CATEGORY_LABELS[a.category], a.identifier or "-"]
            for i, a in enumerate(w.assets, 1)
        ])

    attestation = next((c for c in clause_set.clauses if c.clause_id == "CL-ATTESTATION"), None)
    doc.add_heading("Signature and attestation", level=2)
    if attestation:
        doc.add_paragraph(attestation.text).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    doc.add_paragraph("\nPlace: ____________________          Date: ____________________")
    doc.add_paragraph(f"\n\n______________________________\n{w.testator_name} (Testator)")
    doc.add_paragraph(
        "Signed by the above-named Testator as their last Will in our presence, both of us being present "
        "at the same time, and we have, at the Testator's request and in the Testator's presence, signed "
        "our names below as attesting witnesses."
    ).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for i, witness in enumerate(w.witnesses, 1):
        doc.add_paragraph(
            f"\n\nWitness {i}: ______________________________\nName: {witness.name}\n"
            f"Address: {witness.address or '______________________________'}"
        )
    return _to_bytes(doc)


def distribution_rows(w: WillData) -> List[List[str]]:
    """One row per asset and recipient: who receives what, and how."""
    rows = []
    sharers = [b for b in w.beneficiaries if b.share_percent]
    for a in w.assets:
        label = describe_asset(a) + (" [HUF share]" if a.ownership == "huf_share" else "")
        if a.specific_beneficiary:
            rows.append([label, _rupees(a.estimated_value), a.specific_beneficiary, "100% (specific gift)",
                         _rupees(a.estimated_value)])
        else:
            for b in sharers:
                amount = a.estimated_value * b.share_percent / 100 if a.estimated_value else None
                rows.append([label, _rupees(a.estimated_value), b.name, f"{b.share_percent:g}%", _rupees(amount)])
    return rows


def beneficiary_totals(w: WillData) -> List[List[str]]:
    rows = []
    for b in w.beneficiaries:
        total, unknown = 0.0, False
        for a in w.assets:
            if a.specific_beneficiary:
                portion = 1.0 if a.specific_beneficiary.casefold() == b.name.casefold() else 0.0
            else:
                portion = (b.share_percent or 0) / 100
            if portion and a.estimated_value is None:
                unknown = True
            total += portion * (a.estimated_value or 0)
        value = _rupees(total) + (" plus items without a stated value" if unknown and total else "")
        if unknown and not total:
            value = "Not stated"
        rows.append([b.name, b.relationship, "Minor" if b.is_minor else "Adult",
                     f"{b.share_percent:g}%" if b.share_percent is not None else "-", value])
    return rows


def build_summary(w: WillData) -> bytes:
    doc = _new_document("Asset Distribution Summary", f"Estate of {w.testator_name}")
    doc.add_paragraph(f"Prepared on {date.today().strftime('%d %B %Y')}. "
                      f"Family structure: {FAMILY_TYPE_LABELS.get(w.family_type or '', '-')}.")
    doc.add_heading("Who receives what", level=2)
    _table(doc, ["Asset", "Estimated value", "Recipient", "Share", "Estimated amount"], distribution_rows(w))
    doc.add_heading("Totals by beneficiary", level=2)
    _table(doc, ["Beneficiary", "Relationship", "Status", "Share of general estate", "Estimated total"],
           beneficiary_totals(w))
    doc.add_heading("Key appointments", level=2)
    rows = [["Executor", w.executor_name or "-"]]
    if w.alternate_executor_name:
        rows.append(["Alternate executor", w.alternate_executor_name])
    if w.minor_guardian:
        rows.append(["Guardian for minors", w.minor_guardian])
    rows.append(["Residue goes to", w.residuary_beneficiary or "Beneficiaries in their stated shares"])
    rows.append(["Witnesses", ", ".join(x.name for x in w.witnesses)])
    _table(doc, ["Role", "Person"], rows)
    doc.add_paragraph("Values are the testator's own estimates and are shown for planning only. "
                      "The will itself distributes assets by share, not by amount.").runs[0].italic = True
    return _to_bytes(doc)


def checklist_items(w: WillData) -> List[List[str]]:
    witnesses = " and ".join(x.name for x in w.witnesses)
    items = [
        ["Review", "Read the whole draft and check every name, address, asset and share."],
        ["Review", "Have a qualified advocate review the draft before you sign it."],
        ["Print", "Print the final will on good paper. Stamp paper is not required for a will."],
        ["Sign", f"Sign at the end of the will, and sign or initial every page, with {witnesses} both present. "
                 "(Indian Succession Act 1925, section 63)"],
        ["Sign", "Each witness signs in your presence and writes their full name and address."],
        ["Sign", "Make sure neither witness, nor a witness's spouse, benefits under the will."],
        ["Sign", "Fill in the place and date of signing."],
        ["Optional", "Ask your doctor for a certificate of sound mind dated the same day, especially if you "
                     "are elderly or unwell."],
        ["Optional", "Register the will at the Sub-Registrar's office. Registration is optional but makes the "
                     "will harder to dispute. (Registration Act 1908, section 18)"],
        ["After", f"Tell {w.executor_name} that they are the executor and where the original is kept."],
        ["After", "Keep the original in a safe place and do not staple, mark or alter it after signing."],
        ["After", "Keep nominations on bank accounts, insurance and investments consistent with the will."],
        ["After", "Make a new will, or a codicil signed and witnessed the same way, if your family or assets change."],
        ["After", "After death, the executor should take legal advice on whether probate is needed for the "
                  "assets and place concerned."],
    ]
    if w.family_type == "huf":
        items.insert(2, ["Review", "Confirm which assets are HUF property. The will can pass only your own "
                                   "undivided share in them. (Hindu Succession Act 1956, section 30)"])
    if w.minor_beneficiaries:
        items.insert(2, ["Review", f"Confirm that {w.minor_guardian} agrees to act as guardian for "
                                   + ", ".join(b.name for b in w.minor_beneficiaries) + "."])
    return items


def build_checklist(w: WillData) -> bytes:
    doc = _new_document("Will Execution Checklist", f"For {w.testator_name}")
    doc.add_paragraph("A will is valid only if it is signed and witnessed correctly. "
                      "Work through each step and tick it off.")
    _table(doc, ["Done", "Stage", "Step"], [["☐", stage, step] for stage, step in checklist_items(w)])
    return _to_bytes(doc)


def build_all(w: WillData, clause_set: ClauseSet, retrieved: List[Dict]) -> Dict[str, bytes]:
    slug = "_".join((w.testator_name or "will").split())
    return {
        f"{slug}_Will_Draft.docx": build_will(w, clause_set, retrieved),
        f"{slug}_Asset_Distribution_Summary.docx": build_summary(w),
        f"{slug}_Execution_Checklist.docx": build_checklist(w),
    }


def zip_documents(files: Dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()
