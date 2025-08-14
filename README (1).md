# AI Personal Finance Analyzer

A simple, production-ready Streamlit app to ingest bank statements from CSV (and optionally PDFs), clean and standardize transactions, categorize expenses with rule-based keyword matching, visualize spending, surface simple tips, and let you download the cleaned CSV.

## Features

- **Upload** one or more CSVs (MVP) or PDFs (optional)
- **Auto-detect** columns for Date, Description, and Amount (supports separate debit/credit)
- **Clean and standardize** to columns: Date, Description, Amount (+ YearMonth, PredictedCategory)
- **Rule-based categorization** (food, transport, subscription, shopping, housing, utilities, health, income, other)
- **KPIs + Matplotlib charts**: spend by category (bar), monthly trend (line)
- **Smart tips**: top-category > 40%, MoM increase > 25%, eating-out > groceries
- **Download cleaned CSV**
- **Optional**: generate synthetic statement PDFs and a manifest, then download as a ZIP

## Run Locally

### Install dependencies
```bash
pip install -r requirements.txt
```

### Launch the app
```bash
streamlit run app.py
```
Open the URL shown in your terminal (usually http://localhost:8501).

## Deploy on Streamlit Cloud

1. Push this repository to GitHub
2. Create a new Streamlit app on Streamlit Cloud, point it to `app.py`
3. Streamlit Cloud will install packages from `requirements.txt`

## CSV vs PDF Inputs

- **CSV** is the primary ingestion method. The app auto-detects likely columns.  
- If both debit and credit exist, it computes a single Amount = credit - debit.  
- For **PDFs**, the parser expects lines like:  
  ```
  YYYY-MM-DD <description> <amount>
  ```
  Example: `2024-02-14 Starbucks -12.50`  
- Use the sample generator to create compatible PDFs.

## Generate Sample PDFs (Optional)

In the app, open the **"Generate Sample PDFs"** tab and click the button to create a small dataset.  
A `pdf_dataset.zip` file will be offered for download, containing synthetic PDFs and a `manifest.csv`.

## Notes

- Expenses are negative amounts; income is positive.  
- For charts and KPIs, expense magnitudes are used (income is ignored).  
- The app handles missing columns gracefully and shows warnings without crashing.
