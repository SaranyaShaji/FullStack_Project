import csv
import os
import random
import string
import tempfile
from datetime import datetime, timedelta
from typing import Tuple
import zipfile

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


def _random_description() -> str:
    vendors = [
        "Amazon",
        "Starbucks",
        "Local Restaurant",
        "Grocery Mart",
        "Uber",
        "Lyft",
        "Gym Membership",
        "Best Buy",
        "Apple Store",
        "Pharmacy",
        "Rent",
        "Internet Provider",
        "Water Utility",
        "Shell Fuel",
        "Clinic Visit",
    ]
    return random.choice(vendors)


def _random_amount() -> float:
    # Mix of expenses (negative) and occasional income (positive)
    if random.random() < 0.85:  # 85% expenses
        return round(-random.uniform(5.0, 300.0), 2)
    return round(random.uniform(50.0, 1000.0), 2)


def _random_date(start_days_ago: int = 120, end_days_ago: int = 0) -> datetime:
    delta_days = random.randint(end_days_ago, start_days_ago)
    return datetime.today() - timedelta(days=delta_days)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_pdf(file_path: str, rows) -> None:
    c = canvas.Canvas(file_path, pagesize=LETTER)
    width, height = LETTER

    y = height - 72
    c.setFont("Helvetica", 11)
    c.drawString(72, y, "Bank Statement")
    y -= 24

    for idx, row in enumerate(rows, start=1):
        if y < 72:
            c.showPage()
            y = height - 72
            c.setFont("Helvetica", 11)
        # Format: YYYY-MM-DD Description amount
        line = f"{row['date']} {row['description']} {row['amount']:.2f}"
        c.drawString(72, y, line)
        y -= 16

    c.showPage()
    c.save()


def generate_fake_statements(n_pdfs: int = 3, out_dir: str = "pdf_dataset") -> Tuple[str, str]:
    """
    Create n_pdfs simple bank-statement PDFs with synthetic transactions
    and write a manifest.csv. Return (out_dir, zip_path).

    Each PDF will have 40-80 lines of transactions in the format:
    YYYY-MM-DD Description -45.60

    The dataset is zipped to <out_dir>.zip in the current working directory.
    """
    # Use a temp dir to build, then copy to cwd/out_dir
    base_dir = os.getcwd()
    work_dir = os.path.join(base_dir, out_dir)
    _ensure_dir(work_dir)

    manifest_rows = []

    for i in range(n_pdfs):
        num_rows = random.randint(40, 80)
        rows = []
        for _ in range(num_rows):
            d = _random_date()
            date_str = d.strftime("%Y-%m-%d")
            desc = _random_description()
            amt = _random_amount()
            rows.append({"date": date_str, "description": desc, "amount": amt})

        pdf_name = f"statement_{i+1:02d}.pdf"
        pdf_path = os.path.join(work_dir, pdf_name)
        _write_pdf(pdf_path, rows)

        for r in rows:
            manifest_rows.append([pdf_name, r["date"], r["description"], f"{r['amount']:.2f}"])

    # Write manifest
    manifest_path = os.path.join(work_dir, "manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "date", "description", "amount"])
        writer.writerows(manifest_rows)

    # Zip folder
    zip_path = os.path.join(base_dir, f"{out_dir}.zip")
    # If existing, remove to avoid appending
    if os.path.exists(zip_path):
        os.remove(zip_path)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(work_dir):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, work_dir)
                zf.write(full_path, arcname=os.path.join(out_dir, arcname))

    return out_dir, zip_path