import io
import re
import zipfile
from datetime import datetime
from typing import List, Optional, Tuple, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import IsolationForest
from statsmodels.tsa.arima.model import ARIMA

# Optional forecasters
try:
    from prophet import Prophet
    HAS_PROPHET = True
except Exception:
    HAS_PROPHET = False

try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except Exception:
    HAS_PMDARIMA = False

from pdf_generator import generate_fake_statements

# Optional OCR dependencies flags
try:
    import pytesseract  # type: ignore
    HAS_TESSERACT = True
except Exception:
    HAS_TESSERACT = False

try:
    from pdf2image import convert_from_bytes  # type: ignore
    HAS_PDF2IMAGE = True
except Exception:
    HAS_PDF2IMAGE = False

# Flexible date and amount patterns for non-tabular PDFs
DATE_ANY_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}[\-/]\d{2}[\-/]\d{4})\b")
AMOUNT_ANY_PATTERN = re.compile(r"[\-–(]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?")


def _normalize_amount_token(token: str) -> Optional[float]:
    if token is None:
        return None
    t = token.strip().replace("$", "").replace(",", "")
    negative = False
    if t.startswith("(") and t.endswith(")"):
        negative = True
        t = t.strip("()")
    if t.startswith("-") or t.startswith("–"):
        negative = True
        t = t[1:]
    try:
        val = float(t)
        if negative:
            val = -abs(val)
        return val
    except Exception:
        return None


def _parse_lines_to_df(lines: List[str]) -> pd.DataFrame:
    rows = []
    for raw_line in lines:
        line = (raw_line or "").strip()
        if not line:
            continue
        # First try the strict pattern (ISO date first)
        m = PDF_LINE_PATTERN.match(line)
        if m:
            date_str = m.group("date").strip()
            desc = m.group("desc").strip()
            amt_tok = m.group("amount").strip()
            amt_val = _normalize_amount_token(amt_tok)
            if amt_val is not None:
                rows.append({"Date": date_str, "Description": desc, "Amount": amt_val})
            continue
        # Fallback: look for any date and amount tokens in the line
        dm = DATE_ANY_PATTERN.search(line)
        am = AMOUNT_ANY_PATTERN.search(line)
        if dm and am:
            date_str = dm.group(1)
            amt_val = _normalize_amount_token(am.group(0))
            if amt_val is None:
                continue
            # Description is the line minus date and amount
            start, end = dm.span(1)
            astart, aend = am.span(0)
            parts = [line[:start], line[end:astart], line[aend:]]
            desc = " ".join(p.strip() for p in parts if p.strip())
            rows.append({"Date": date_str, "Description": desc, "Amount": amt_val})
    return pd.DataFrame(rows, columns=["Date", "Description", "Amount"]) if rows else pd.DataFrame(columns=["Date", "Description", "Amount"])  


def _ocr_pdf_to_text_lines(file_bytes: bytes) -> List[str]:
    if not (HAS_TESSERACT and HAS_PDF2IMAGE):
        return []
    try:
        images = convert_from_bytes(file_bytes)
        text_lines: List[str] = []
        for img in images:
            txt = pytesseract.image_to_string(img) or ""
            if not txt:
                continue
            text_lines.extend(txt.splitlines())
        return text_lines
    except Exception:
        return []


# ------- Robust CSV ingestion and standardization helpers -------

CSV_SYNONYMS = {
    "Date": [
        "date", "transaction date", "posting date", "value date", "txn date", "time", "timestamp",
    ],
    "Description": [
        "description", "merchant", "narration", "payee", "details", "memo",
    ],
    "Amount": [
        "amount", "amt", "value", "debit", "credit", "transaction amount", "amount (inr)", "amount (usd)",
    ],
}


def _normalize_header_token(token: str) -> str:
    return (token or "").strip().lower()


def _find_header_index(lines: List[str]) -> int:
    """Scan the first ~10 lines to find a likely header based on synonyms."""
    max_scan = min(10, len(lines))
    expected = {k: set(map(str.lower, v)) for k, v in CSV_SYNONYMS.items()}
    for idx in range(max_scan):
        parts = [p.strip().strip('"\'') for p in (lines[idx] or "").split(',')]
        tokens = set(_normalize_header_token(p) for p in parts if p)
        # If any expected term appears in tokens, consider this a header
        if any(any(term in tokens for term in terms) for terms in expected.values()):
            return idx
    return 0


def read_messy_csv(files: List) -> pd.DataFrame:
    """Read one or more CSVs robustly, auto-detect header row, concatenate, drop empties."""
    dfs: List[pd.DataFrame] = []
    for f in files:
        try:
            content = f.getvalue().decode("utf-8", errors="ignore")
        except Exception:
            try:
                content = f.getvalue().decode("latin1", errors="ignore")
            except Exception:
                continue
        lines = content.splitlines()
        header_idx = _find_header_index(lines)
        try:
            df = pd.read_csv(
                io.StringIO(content),
                header=header_idx,
                engine="python",
                on_bad_lines="skip",
                skip_blank_lines=True,
            )
        except Exception:
            try:
                df = pd.read_csv(io.StringIO(content))
            except Exception:
                continue
        # Drop fully empty columns/rows; strip headers
        df.columns = [c.strip() for c in df.columns]
        df = df.dropna(how="all").dropna(axis=1, how="all")
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).dropna(how="all")


def map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str], bool]:
    """Map flexible CSV headers to Date, Description, Amount with synonyms.

    Returns (df_mapped, mapping, used_manual_ui)
    """
    used_manual = False
    if df is None or df.empty:
        return pd.DataFrame(), {}, used_manual

    lower_map = {c.lower().strip(): c for c in df.columns}

    def find_candidate(key: str) -> Optional[str]:
        for syn in CSV_SYNONYMS[key]:
            if syn in lower_map:
                return lower_map[syn]
        # partial contains
        for lk, orig in lower_map.items():
            for syn in CSV_SYNONYMS[key]:
                if syn in lk:
                    return orig
        return None

    date_col = find_candidate("Date")
    desc_col = find_candidate("Description")
    amt_col = find_candidate("Amount")

    # Build mapping UI if missing any
    missing_any = (date_col is None) or (desc_col is None) or (amt_col is None)
    if missing_any:
        used_manual = True
        with st.expander("Manual column mapping", expanded=True):
            date_col = st.selectbox("Pick Date column", list(df.columns), index=0 if date_col is None else list(df.columns).index(date_col), key="map_date")
            desc_col = st.selectbox("Pick Description column", list(df.columns), index=0 if desc_col is None else list(df.columns).index(desc_col), key="map_desc")
            amt_col = st.selectbox("Pick Amount column", list(df.columns), index=0 if amt_col is None else list(df.columns).index(amt_col), key="map_amount")

    # If separate debit/credit exist, synthesize Amount later in standardization
    df_mapped = df.copy()
    mapping = {"Date": date_col, "Description": desc_col, "Amount": amt_col}
    return df_mapped, mapping, used_manual


def standardize_transactions(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Return standardized DataFrame with Date, Description, Amount and YearMonth.

    - Coerce Date; drop invalid
    - Normalize Amount from provided Amount or compute from debit/credit if present
    - Ensure final columns and add YearMonth
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Description", "Amount", "YearMonth"])  

    result = pd.DataFrame()
    # Dates
    date_src = mapping.get("Date")
    if date_src and date_src in df.columns:
        result["Date"] = pd.to_datetime(df[date_src], errors="coerce")
    else:
        result["Date"] = pd.NaT

    # Description
    desc_src = mapping.get("Description")
    if desc_src and desc_src in df.columns:
        result["Description"] = df[desc_src].astype(str)
    else:
        result["Description"] = ""

    # Amounts
    amt_src = mapping.get("Amount")
    amt_series = None
    if amt_src and amt_src in df.columns:
        amt_series = df[amt_src].astype(str)
    else:
        # Try debit/withdrawal and credit/deposit synthesis
        debit_col = None
        credit_col = None
        for col in df.columns:
            cl = col.lower()
            if debit_col is None and ("debit" in cl or "withdrawal" in cl):
                debit_col = col
            if credit_col is None and ("credit" in cl or "deposit" in cl):
                credit_col = col
        if debit_col or credit_col:
            debit = pd.to_numeric(df.get(debit_col, 0), errors="coerce").fillna(0.0)
            credit = pd.to_numeric(df.get(credit_col, 0), errors="coerce").fillna(0.0)
            result["Amount"] = (credit - debit).astype(float)
        else:
            result["Amount"] = np.nan

    if amt_series is not None:
        # Normalize tokens: remove currency, commas, parentheses
        cleaned = amt_series.str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
        neg_mask = cleaned.str.match(r"^\(.*\)$") | cleaned.str.startswith("-") | cleaned.str.startswith("–")
        cleaned = cleaned.str.replace(r"[()–]", "", regex=True).str.lstrip("-")
        result["Amount"] = pd.to_numeric(cleaned, errors="coerce")
        result.loc[neg_mask, "Amount"] = -result.loc[neg_mask, "Amount"].abs()

    # Finalize
    result = result.dropna(subset=["Date", "Amount"]).reset_index(drop=True)
    result["YearMonth"] = result["Date"].dt.to_period("M").astype(str)

    # Ensure column order
    cols = ["Date", "Description", "Amount"] + [c for c in result.columns if c not in ["Date", "Description", "Amount"]]
    return result[cols]


def validate_std(df: pd.DataFrame, ctx: str = "standardized table") -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        st.warning(
            f"No valid {ctx} could be created. Upload a CSV with Date/Description/Amount, or a line-based PDF like 'YYYY-MM-DD  Description  Amount'."
        )
        st.stop()
    missing = {"Date", "Description", "Amount"} - set(df.columns)
    if missing:
        st.warning(f"Missing required columns: {', '.join(sorted(missing))}.")
        st.stop()
    return df


def ensure_predicted_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Guarantee df has a 'PredictedCategory' column.
    If missing, create it via rule-based categorize(desc) with a safe default 'Uncategorized'.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    if "PredictedCategory" not in df.columns:
        # If an existing 'Category' column is present, reuse it
        if "Category" in df.columns:
            df = df.copy()
            df["PredictedCategory"] = df["Category"].astype(str)
        else:
            def _cat(desc: str) -> str:
                s = (str(desc) or "").lower()
                rules = {
                    "food": ["restaurant","cafe","coffee","grocery","supermarket","eatery","starbucks","mcdonald"],
                    "transport": ["uber","lyft","taxi","bus","train","fuel","gas","shell"],
                    "subscription": ["netflix","spotify","prime","gym","membership","subscription"],
                    "shopping": ["amazon","store","mall","apple","best buy","flipkart"],
                    "housing": ["rent","mortgage"],
                    "utilities": ["hydro","electric","electricity","water","internet","phone","rogers","bell"],
                    "health": ["pharmacy","doctor","clinic","hospital","medic"],
                    "income": ["salary","payroll","bonus","freelance"],
                }
                for cat, kws in rules.items():
                    if any(k in s for k in kws):
                        return cat
                return "Uncategorized"
            df = df.copy()
            if "Description" in df.columns:
                df["PredictedCategory"] = df["Description"].apply(_cat)
            else:
                df["PredictedCategory"] = "Uncategorized"
    return df


# -----------------------
# Session defaults init
# -----------------------

def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("df_std", None)
    ss.setdefault("version_label", "v1.0")
    ss.setdefault("anomaly_contamination", 0.05)
    ss.setdefault("top_category_threshold", 0.35)
    ss.setdefault("mom_increase_threshold", 0.20)
    ss.setdefault("use_short_history_fallback", True)
    ss.setdefault("min_history_months", 6)
    ss.setdefault("tips_rendered", False)

_init_state()

# -----------------------
# Streamlit Page Config
# -----------------------
st.set_page_config(
    page_title="AI Personal Finance Analyzer",
    page_icon="💸",
    layout="wide",
)

st.markdown(
    """
<style>
/***** Soft card look *****/
.block-container { padding-top: 1rem; }
.dataframe th, .dataframe td { padding: 6px 10px; }
.kpi { padding: 10px; border-radius: 12px; border: 1px solid #eee; }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------
# Helper Functions
# -----------------------

def detect_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Detect likely date, description, and amount columns by common synonyms.

    Returns a tuple: (date_col, desc_col, amount_col)
    Any element may be None if not detected.
    """
    if df is None or df.empty:
        return None, None, None

    cols_lower = {c.lower(): c for c in df.columns}

    date_candidates = [
        "date",
        "transaction_date",
        "time",
        "timestamp",
    ]
    desc_candidates = [
        "description",
        "merchant",
        "payee",
        "details",
        "category",
    ]
    amount_candidates = [
        "amount",
        "value",
        "debit",
        "credit",
    ]

    def first_match(candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in cols_lower:
                return cols_lower[c]
        # Fallback: any column containing the keyword
        for c_lower, orig in cols_lower.items():
            for c in candidates:
                if c in c_lower:
                    return orig
        return None

    date_col = first_match(date_candidates)
    desc_col = first_match(desc_candidates)
    amount_col = first_match(amount_candidates)

    # Friendly message if required columns are missing
    missing_any = (date_col is None) or (desc_col is None) or (amount_col is None)
    if missing_any:
        st.warning("Could not detect required columns (Date, Description, Amount). Please check your file or use the sample CSV.")
        st.stop()

    return date_col, desc_col, amount_col


def _find_debit_credit_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Attempt to find separate debit and credit columns by name.

    Matches if column name contains 'debit' or 'credit' (case-insensitive).
    """
    debit_col = None
    credit_col = None
    for c in df.columns:
        c_low = c.lower()
        if "debit" in c_low and debit_col is None:
            debit_col = c
        if "credit" in c_low and credit_col is None:
            credit_col = c
    return debit_col, credit_col


def standardize_df(
    df: pd.DataFrame, date_col: Optional[str], desc_col: Optional[str], amount_col: Optional[str]
) -> pd.DataFrame:
    """Return a standardized DataFrame with at least 'Date', 'Description', 'Amount' columns.

    - If both debit and credit columns exist, compute Amount = credit - debit.
    - Else use detected amount column.
    - Keep other columns intact.
    - Do not drop rows here; cleaning happens separately.
    """
    df = df.copy()

    # Compute Amount when debit/credit exist
    debit_col, credit_col = _find_debit_credit_columns(df)
    if debit_col is not None and credit_col is not None:
        debit = pd.to_numeric(df[debit_col], errors="coerce").fillna(0.0)
        credit = pd.to_numeric(df[credit_col], errors="coerce").fillna(0.0)
        df["Amount"] = credit - debit
    elif amount_col is not None and amount_col in df.columns:
        df["Amount"] = pd.to_numeric(df[amount_col], errors="coerce")
    else:
        # If cannot detect amount, create empty numeric column
        df["Amount"] = pd.to_numeric(pd.Series([np.nan] * len(df)))

    # Map date/description
    if date_col is not None and date_col in df.columns:
        df["Date"] = df[date_col]
    else:
        df["Date"] = pd.NaT

    if desc_col is not None and desc_col in df.columns:
        df["Description"] = df[desc_col].astype(str)
    else:
        # If no description, try to synthesize from row index
        df["Description"] = df.index.to_series().astype(str)

    # Ensure column order has the three primary columns first, but keep others
    front_cols = ["Date", "Description", "Amount"]
    other_cols = [c for c in df.columns if c not in front_cols]
    df = df[front_cols + other_cols]

    return df


def quality_report_and_standardize(df_raw: pd.DataFrame, date_col: Optional[str], desc_col: Optional[str], amount_col: Optional[str]) -> Tuple[dict, pd.DataFrame]:
    """Compute a quick data quality report and return a standardized 3-column DataFrame.

    - Counts total rows, duplicates, invalid dates, invalid amounts.
    - Drops duplicates and invalids, returns only Date, Description, Amount.
    """
    report = {
        "rows_total": int(len(df_raw) if df_raw is not None else 0),
        "rows_dupe": 0,
        "rows_invalid_date": 0,
        "rows_invalid_amount": 0,
    }
    if df_raw is None or df_raw.empty:
        return report, pd.DataFrame(columns=["Date", "Description", "Amount"])  

    # Count and drop duplicates (by all columns)
    dupe_mask = df_raw.duplicated(keep="first")
    report["rows_dupe"] = int(dupe_mask.sum())
    df_dedup = df_raw.loc[~dupe_mask].copy()

    # Standardize minimal columns
    std = standardize_df(df_dedup, date_col, desc_col, amount_col)
    std = std[["Date", "Description", "Amount"]].copy()

    # Invalid dates/amounts counts before dropping
    dates_parsed = pd.to_datetime(std["Date"], errors="coerce")
    amounts_num = pd.to_numeric(std["Amount"], errors="coerce")
    report["rows_invalid_date"] = int(dates_parsed.isna().sum())
    report["rows_invalid_amount"] = int(amounts_num.isna().sum())

    # Drop invalids and return parsed
    out = pd.DataFrame({
        "Date": dates_parsed,
        "Description": std["Description"].astype(str),
        "Amount": amounts_num,
    })
    out = out.dropna(subset=["Date", "Amount"]).reset_index(drop=True)

    return report, out


def largest_transactions(df_std: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top-N transactions by absolute Amount from a standardized df."""
    if df_std is None or df_std.empty:
        return pd.DataFrame(columns=["Date", "Description", "Amount"])  
    d = df_std.copy()
    d["AbsAmount"] = d["Amount"].abs()
    res = d.sort_values("AbsAmount", ascending=False).head(n).drop(columns=["AbsAmount"])
    return res


def categorize(desc: str) -> str:
    """Categorize a transaction description via simple keyword mapping (case-insensitive)."""
    if not isinstance(desc, str):
        return "other"
    text = desc.lower()

    mapping = {
        "food": ["restaurant", "cafe", "coffee", "grocery", "supermarket"],
        "transport": ["uber", "lyft", "taxi", "bus", "train", "fuel", "gas", "shell"],
        "subscription": ["netflix", "spotify", "gym", "membership", "subscription"],
        "shopping": ["amazon", "store", "mall", "apple", "best buy"],
        "housing": ["rent", "mortgage"],
        "utilities": ["hydro", "electricity", "water", "internet", "phone", "rogers", "bell"],
        "health": ["pharmacy", "doctor", "clinic", "hospital"],
        "income": ["salary", "payroll", "bonus", "freelance"],
    }

    for category, keywords in mapping.items():
        for kw in keywords:
            if kw in text:
                return category

    return "other"


def clean_and_enrich(df_std: pd.DataFrame) -> pd.DataFrame:
    """Clean standardized DataFrame and add derived columns.

    - Parse Date to datetime (coerce errors), drop invalid
    - Ensure Amount numeric (coerce errors), drop invalid
    - Create YearMonth = YYYY-MM
    - Add PredictedCategory
    """
    df = df_std.copy()

    # Dates
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).reset_index(drop=True)

    # Amounts
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df.dropna(subset=["Amount"]).reset_index(drop=True)

    # Derived
    df["YearMonth"] = df["Date"].dt.strftime("%Y-%m")
    df["PredictedCategory"] = df["Description"].astype(str).apply(categorize)

    return df


def compute_kpis_and_groups(df_std: pd.DataFrame) -> Tuple[float, pd.DataFrame, pd.DataFrame]:
    """Compute Total Expenses and grouped sums for charts.

    - Expenses are rows where Amount < 0. Income >= 0 is ignored for expense sums.
    - For expense aggregations, use absolute values of Amount.

    Returns (total_expenses, by_category_df, by_month_df)
    where by_category_df has columns [PredictedCategory, Spend]
    and by_month_df has columns [YearMonth, Spend]
    """
    if df_std.empty:
        return 0.0, pd.DataFrame(columns=["PredictedCategory", "Spend"]), pd.DataFrame(columns=["YearMonth", "Spend"]) 

    expenses = df_std[df_std["Amount"] < 0].copy()
    expenses["Spend"] = expenses["Amount"].abs()

    total_expenses = float(expenses["Spend"].sum())

    by_category = (
        expenses.groupby("PredictedCategory", dropna=False)["Spend"].sum().reset_index()
    ).sort_values("Spend", ascending=False)

    by_month = (
        expenses.groupby("YearMonth")["Spend"].sum().reset_index().sort_values("YearMonth")
    )

    return total_expenses, by_category, by_month


def render_charts(by_category: pd.DataFrame, by_month: pd.DataFrame) -> Tuple[plt.Figure, plt.Figure]:
    """Render Matplotlib charts: bar (by category) and line (monthly trend). Returns figures."""
    # Spend by Category - Bar
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    if not by_category.empty:
        ax1.bar(by_category["PredictedCategory"].astype(str), by_category["Spend"].values, color="#4C78A8")
        ax1.set_title("Spend by Category")
        ax1.set_xlabel("Category")
        ax1.set_ylabel("Spend")
        ax1.tick_params(axis='x', rotation=30)
    else:
        ax1.text(0.5, 0.5, "No expense data", ha="center", va="center")
        ax1.axis("off")

    # Monthly Spend Trend - Line
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    if not by_month.empty:
        ax2.plot(by_month["YearMonth"], by_month["Spend"].values, marker="o", color="#F58518")
        ax2.set_title("Monthly Spend Trend")
        ax2.set_xlabel("Year-Month")
        ax2.set_ylabel("Spend")
        ax2.tick_params(axis='x', rotation=30)
    else:
        ax2.text(0.5, 0.5, "No monthly data", ha="center", va="center")
        ax2.axis("off")

    return fig1, fig2


def generate_tips(df_clean: pd.DataFrame, by_category: pd.DataFrame, by_month: pd.DataFrame) -> List[str]:
    """Generate simple smart tips based on spend distribution and trends.

    Rules:
    - If top category > 40% of total spend → High spending on X (over 40%).
    - If last month > previous month by > 25% → Spending increased >25% MoM.
    - If Restaurant spend > Market/Grocery spend → Eating out higher than groceries.
    """
    tips: List[str] = []

    # Guard empty groups
    if by_category is None or by_category.empty:
        return tips

    # Rule 1: Top category dominance
    if not by_category.empty:
        total = by_category["Spend"].sum()
        top_row = by_category.iloc[0]
        if total > 0:
            share = float(top_row["Spend"]) / float(total)
            if share > 0.40:
                tips.append(f"High spending on {top_row['PredictedCategory']} (over 40%).")

    # Rule 2: MoM increase > 25%
    if by_month is not None and len(by_month) >= 2:
        last = by_month.iloc[-1]["Spend"]
        prev = by_month.iloc[-2]["Spend"]
        if prev > 0 and (last > 1.25 * prev):
            tips.append("Spending increased >25% MoM.")

    # Rule 3: Restaurants vs Groceries comparison from raw descriptions
    if not df_clean.empty:
        expenses = df_clean[df_clean["Amount"] < 0].copy()
        expenses["Spend"] = expenses["Amount"].abs()
        desc = expenses["Description"].astype(str).str.lower().fillna("")
        is_restaurant = desc.str.contains("restaurant|cafe|coffee")
        is_grocery = desc.str.contains("grocery|supermarket|market")
        spend_restaurant = float(expenses.loc[is_restaurant, "Spend"].sum())
        spend_grocery = float(expenses.loc[is_grocery, "Spend"].sum())
        if spend_restaurant > spend_grocery and spend_restaurant > 0 and spend_grocery >= 0:
            tips.append("Eating out higher than groceries.")

    return tips


def render_smart_tips(tips: List[str]) -> None:
    tips = tips or []
    with st.expander("Smart Tips", expanded=False):
        if tips:
            for tip in tips:
                st.success(tip)
        else:
            st.info("No specific tips at this time.")


# ML Helpers ---------------------------------------------------------------

@st.cache_data(show_spinner=False)
def monthly_agg(df_std: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly spend (expenses as positive magnitudes) and income.

    Returns a DataFrame indexed by YearMonth with columns:
    - MonthlySpend: sum of absolute expenses per month (Amount < 0)
    - MonthlyIncome: sum of positive income per month (Amount > 0)
    """
    if df_std is None or df_std.empty or "YearMonth" not in df_std.columns:
        return pd.DataFrame(columns=["MonthlySpend", "MonthlyIncome"]).astype({})

    df = df_std.copy()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

    expenses = df[df["Amount"] < 0].copy()
    expenses["Spend"] = expenses["Amount"].abs()
    spend_by_month = expenses.groupby("YearMonth")["Spend"].sum()

    income = df[df["Amount"] > 0].copy()
    income_by_month = income.groupby("YearMonth")["Amount"].sum()

    agg = pd.DataFrame({
        "MonthlySpend": spend_by_month,
        "MonthlyIncome": income_by_month,
    }).fillna(0.0)

    agg = agg.sort_index()
    return agg


def _next_month_labels(last_yearmonth: Optional[str], steps: int) -> List[str]:
    """Generate future YYYY-MM labels given a last YearMonth string.

    If last_yearmonth is None, use the current month as base.
    """
    if not last_yearmonth:
        base = datetime.today().replace(day=1)
    else:
        try:
            base = datetime.strptime(last_yearmonth + "-01", "%Y-%m-%d")
        except Exception:
            base = datetime.today().replace(day=1)
    labels: List[str] = []
    year = base.year
    month = base.month
    for _ in range(steps):
        # Increment month
        month += 1
        if month > 12:
            month = 1
            year += 1
        labels.append(f"{year:04d}-{month:02d}")
    return labels


@st.cache_data(show_spinner=False)
def detect_anomalies(df_std: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Detect anomalies using IsolationForest on absolute transaction amounts.

    Adds columns:
    - AnomalyScore: higher values indicate more anomalous
    - IsAnomaly: boolean flag
    """
    df = df_std.copy()
    if df.empty:
        df["AnomalyScore"] = []
        df["IsAnomaly"] = []
        return df

    amounts = pd.to_numeric(df["Amount"], errors="coerce").abs().fillna(0.0)
    X = amounts.values.reshape(-1, 1)

    if len(df) < 10:
        # Too few samples; no anomalies
        df["AnomalyScore"] = 0.0
        df["IsAnomaly"] = False
        return df

    try:
        clf = IsolationForest(n_estimators=200, contamination=float(contamination), random_state=42)
        clf.fit(X)
        decision = clf.decision_function(X)  # Higher is more normal
        preds = clf.predict(X)  # -1 anomaly, 1 normal
        # Convert to an anomaly score in [0, 1]
        # Lower decision -> more anomalous; invert and min-max scale
        inv = -decision
        inv_min, inv_max = float(inv.min()), float(inv.max())
        if inv_max > inv_min:
            scores = (inv - inv_min) / (inv_max - inv_min)
        else:
            scores = np.zeros_like(inv)
        df["AnomalyScore"] = scores
        df["IsAnomaly"] = (preds == -1)
    except Exception:
        df["AnomalyScore"] = 0.0
        df["IsAnomaly"] = False

    return df


@st.cache_data(show_spinner=False)
def forecast_monthly_spend(df_std: pd.DataFrame, steps: int = 1, use_fallback_if_short: bool = True, min_history_months: int = 6) -> pd.DataFrame:
    """Forecast next-month(s) expense using a time-series model.

    Preference order: Prophet (if available) with monthly freq, then pmdarima
    auto-ARIMA, then ARIMA(1,1,1) fallback. If data is too short and
    `use_fallback_if_short` is True, returns a baseline based on the last 3 months.
    Output columns: YearMonth, PredictedSpend.
    """
    agg = monthly_agg(df_std)
    spend = agg["MonthlySpend"] if not agg.empty else pd.Series([], dtype=float)
    spend = spend.dropna()

    if spend.empty:
        base_label = df_std["YearMonth"].max() if "YearMonth" in df_std.columns and not df_std.empty else None
        labels = _next_month_labels(base_label, steps)
        return pd.DataFrame({"YearMonth": labels, "PredictedSpend": [0.0] * steps})

    try:
        ds_idx = [datetime.strptime(m + "-01", "%Y-%m-%d") for m in spend.index]
    except Exception:
        ds_idx = pd.date_range(start=f"{spend.index.min()}-01", periods=len(spend), freq="MS")
    df_ts = pd.DataFrame({"ds": ds_idx, "y": spend.values})

    if len(df_ts) < max(3, int(min_history_months)):
        if use_fallback_if_short:
            labels = _next_month_labels(spend.index.max() if len(spend) > 0 else None, steps)
            fallback = float(spend.tail(3).mean()) if len(spend) > 0 else 0.0
            return pd.DataFrame({"YearMonth": labels, "PredictedSpend": [fallback] * steps})
        else:
            return pd.DataFrame(columns=["YearMonth", "PredictedSpend"]) 

    try:
        if HAS_PROPHET and len(df_ts) >= 6:
            m = Prophet(weekly_seasonality=False, daily_seasonality=False)
            m.add_seasonality(name="yearly", period=365.25, fourier_order=5)
            m.fit(df_ts)
            future = m.make_future_dataframe(periods=steps, freq="MS")
            forecast = m.predict(future)
            fc = forecast.tail(steps)[["ds", "yhat"]]
            labels = [d.strftime("%Y-%m") for d in fc["ds"]]
            preds = np.maximum(fc["yhat"].values, 0.0)
            return pd.DataFrame({"YearMonth": labels, "PredictedSpend": preds})
        elif HAS_PMDARIMA and len(df_ts) >= 6:
            model = pm.auto_arima(df_ts["y"], seasonal=False, stepwise=True, error_action="ignore", suppress_warnings=True)
            fc = model.predict(n_periods=steps)
            labels = _next_month_labels(spend.index.max(), steps)
            preds = np.maximum(fc, 0.0)
            return pd.DataFrame({"YearMonth": labels, "PredictedSpend": preds})
        else:
            model = ARIMA(df_ts["y"].values, order=(1, 1, 1))
            fitted = model.fit()
            fc = fitted.forecast(steps=steps)
            labels = _next_month_labels(spend.index.max(), steps)
            preds = np.maximum(fc, 0.0)
            return pd.DataFrame({"YearMonth": labels, "PredictedSpend": preds})
    except Exception:
        labels = _next_month_labels(spend.index.max(), steps)
        fallback = float(spend.tail(3).mean()) if len(spend) > 0 else 0.0
        return pd.DataFrame({"YearMonth": labels, "PredictedSpend": [fallback] * steps})


def estimate_monthly_income(df_std: pd.DataFrame) -> float:
    """Estimate monthly income as the median of the last 3 months' income."""
    agg = monthly_agg(df_std)
    if agg.empty:
        return 0.0
    inc = agg["MonthlyIncome"].fillna(0.0)
    last3 = inc.tail(3)
    if last3.empty:
        return float(inc.median()) if len(inc) > 0 else 0.0
    return float(last3.median())


def overspending_risk_probability(df_std: pd.DataFrame) -> float:
    """Estimate a probability of overspending (0-1) using:
    - Next-month spend forecast vs estimated monthly income
    - Month-over-month spend volatility (std/mean)
    Caps to [0, 1].
    """
    fc = forecast_monthly_spend(df_std, steps=1)
    next_spend = float(fc["PredictedSpend"].iloc[0]) if not fc.empty else 0.0
    inc_est = estimate_monthly_income(df_std)
    eps = 1e-8

    ratio = next_spend / (inc_est + eps)  # >1 suggests spend > income
    ratio_component = min(max(ratio, 0.0), 2.0) / 2.0  # 0..1

    agg = monthly_agg(df_std)
    vol_component = 0.0
    if not agg.empty and len(agg) >= 3:
        spend = agg["MonthlySpend"].fillna(0.0)
        mean_spend = float(spend.mean())
        if mean_spend > 0:
            vol = float(spend.diff().std()) / (mean_spend + eps)
            vol_component = float(min(max(vol, 0.0), 1.0))

    risk = 0.7 * ratio_component + 0.3 * vol_component
    return float(min(max(risk, 0.0), 1.0))


def financial_health_score(df_std: pd.DataFrame) -> int:
    """Compute a simple financial health score (0-100).

    Components (badness metrics):
    - Overspending risk (50%)
    - Top category share of total spend (30%)
    - Anomaly rate (20%)

    Score = 100 * (1 - weighted_badness)
    """
    # Overspending risk
    risk = overspending_risk_probability(df_std)

    # Top category share
    total_exp, by_cat, _ = compute_kpis_and_groups(df_std)
    if by_cat is not None and not by_cat.empty and total_exp > 0:
        top_share = float(by_cat.iloc[0]["Spend"]) / float(by_cat["Spend"].sum())
    else:
        top_share = 0.0

    # Anomaly rate among expenses
    df_anom = detect_anomalies(df_std)
    expenses_mask = df_anom["Amount"] < 0
    denom = int(expenses_mask.sum())
    if denom > 0:
        anom_rate = float(df_anom.loc[expenses_mask, "IsAnomaly"].sum()) / float(denom)
    else:
        anom_rate = 0.0

    badness = 0.5 * risk + 0.3 * top_share + 0.2 * anom_rate
    score = int(round(100.0 * (1.0 - min(max(badness, 0.0), 1.0))))
    return int(min(max(score, 0), 100))


@st.cache_data(show_spinner=False)
def short_term_forecast(df_std: pd.DataFrame, horizon_days: int = 14, use_fallback_if_short: bool = True) -> pd.DataFrame:
    """Short-term daily spend forecast using a time-series model (Prophet/pmdarima/ARIMA).

    Aggregates daily expense magnitudes for the last up to 365 days. Returns
    future dates and predicted daily spend for `horizon_days`.
    """
    if df_std is None or df_std.empty or "Date" not in df_std.columns:
        return pd.DataFrame(columns=["Date", "PredictedSpend"])  

    df = df_std.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).reset_index(drop=True)

    if df.empty:
        return pd.DataFrame(columns=["Date", "PredictedSpend"])  

    max_date = df["Date"].max()
    min_date = max_date - pd.Timedelta(days=365)

    expenses = df[(df["Amount"] < 0) & (df["Date"] >= min_date)].copy()
    if expenses.empty:
        future_dates = pd.date_range(max_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
        return pd.DataFrame({"Date": future_dates, "PredictedSpend": np.zeros(horizon_days)})

    expenses["Spend"] = expenses["Amount"].abs()
    daily = expenses.groupby(expenses["Date"].dt.date)["Spend"].sum()
    daily.index = pd.to_datetime(daily.index)

    # Reindex to continuous dates
    all_days = pd.date_range(start=min_date, end=max_date, freq="D")
    daily = daily.reindex(all_days, fill_value=0.0)

    df_ts = pd.DataFrame({"ds": daily.index, "y": daily.values})

    try:
        if HAS_PROPHET and len(df_ts) >= 14:
            m = Prophet(weekly_seasonality=True, daily_seasonality=False)
            m.fit(df_ts)
            future = m.make_future_dataframe(periods=horizon_days, freq="D")
            forecast = m.predict(future)
            fc = forecast.tail(horizon_days)[["ds", "yhat"]]
            preds = np.maximum(fc["yhat"].values, 0.0)
            return pd.DataFrame({"Date": fc["ds"].values, "PredictedSpend": preds})
        elif HAS_PMDARIMA and len(df_ts) >= 14:
            model = pm.auto_arima(df_ts["y"], seasonal=True, m=7, stepwise=True, error_action="ignore", suppress_warnings=True)
            fc = model.predict(n_periods=horizon_days)
            future_dates = pd.date_range(max_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
            preds = np.maximum(fc, 0.0)
            return pd.DataFrame({"Date": future_dates, "PredictedSpend": preds})
        else:
            model = ARIMA(df_ts["y"].values, order=(1, 1, 1))
            fitted = model.fit()
            fc = fitted.forecast(steps=horizon_days)
            future_dates = pd.date_range(max_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
            preds = np.maximum(fc, 0.0)
            return pd.DataFrame({"Date": future_dates, "PredictedSpend": preds})
    except Exception:
        if not use_fallback_if_short:
            return pd.DataFrame(columns=["Date", "PredictedSpend"]) 
        baseline = daily.rolling(window=7, min_periods=1).mean()
        last_ma = float(baseline.iloc[-1]) if len(baseline) > 0 else float(daily.mean())
        future_dates = pd.date_range(max_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
        preds = np.clip(np.random.normal(loc=last_ma, scale=max(last_ma * 0.05, 1e-6), size=horizon_days), 0, None)
        return pd.DataFrame({"Date": future_dates, "PredictedSpend": preds})


PDF_LINE_PATTERN = re.compile(
    r"^\s*(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<desc>.+?)\s+(?P<amount>[\-–(]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?)\s*$"
)


@st.cache_data(show_spinner=False)
def parse_pdf_to_df(file) -> pd.DataFrame:
    """Parse a PDF file-like object into a DataFrame with columns Date, Description, Amount.

    Tries table/text extraction via pdfplumber. Falls back to line-based regex.
    Expected line: YYYY-MM-DD <description> <amount>
    """
    try:
        import pdfplumber
    except Exception:
        return pd.DataFrame(columns=["Date", "Description", "Amount"])  # pdfplumber not available

    # First attempt: simple text extraction with regex across all pages
    all_text_lines = []
    rows = []
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                if not text:
                    continue
                all_text_lines.extend(text.splitlines())
    except Exception:
        return pd.DataFrame(columns=["Date", "Description", "Amount"])  

    for raw_line in all_text_lines:
        line = (raw_line or "").strip()
        if not line:
            continue
        m = PDF_LINE_PATTERN.match(line)
        if not m:
            continue
        date_str = m.group("date").strip()
        desc = m.group("desc").strip()
        amt_str = m.group("amount").strip()
        # Normalize amount
        amt_clean = amt_str.replace("$", "").replace(",", "")
        negative = False
        if amt_clean.startswith("(") and amt_clean.endswith(")"):
            negative = True
            amt_clean = amt_clean.strip("()")
        if amt_clean.startswith("-") or amt_clean.startswith("–"):
            negative = True
            amt_clean = amt_clean[1:]
        try:
            amt_val = float(amt_clean)
            if negative:
                amt_val = -abs(amt_val)
        except Exception:
            continue
        rows.append({"Date": date_str, "Description": desc, "Amount": amt_val})

    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount"]) if rows else pd.DataFrame(columns=["Date", "Description", "Amount"])  

    return df


def read_csv_any(files: List) -> pd.DataFrame:
    """Flexible CSV ingestion wrapper that uses the robust reader and returns a concatenated DataFrame."""
    return read_messy_csv(files)


def normalize_schema(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw parsed data to the standard schema: Date, Description, Amount, YearMonth."""
    df_mapped, mapping, _used_manual = map_columns(df_raw)
    df_std = standardize_transactions(df_mapped, mapping)
    df_std = validate_std(df_std, ctx="standardized table")
    return df_std


def parse_pdf_any(file) -> pd.DataFrame:
    """Try multiple PDF parsing strategies (Table -> Text -> OCR) and return a raw DataFrame.

    Sets st.session_state["last_pdf_parser"] = "Table" | "Text" | "OCR" when successful.
    """
    try:
        import pdfplumber
    except Exception:
        st.warning("PDF parsing library missing. Please upload a CSV instead.")
        return pd.DataFrame()

    file_bytes = None
    try:
        file_bytes = file.getvalue()
    except Exception:
        pass

    # A) Table extractor
    try:
        if file_bytes is not None:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                candidate_frames: List[pd.DataFrame] = []
                for page in pdf.pages:
                    tables = page.extract_tables() or []
                    for tbl in tables:
                        # Basic validity: shape and column count
                        if not tbl or len(tbl) < 2:
                            continue
                        num_cols = max(len(r) for r in tbl if r)
                        if num_cols < 2 or num_cols > 6:
                            continue
                        df_tbl = pd.DataFrame(tbl)
                        # Heuristic: first row could be header if it's all strings
                        header = df_tbl.iloc[0].astype(str).tolist()
                        if all(isinstance(h, str) for h in header):
                            df_tbl.columns = [str(x).strip() for x in header]
                            df_tbl = df_tbl.drop(index=0).reset_index(drop=True)
                        candidate_frames.append(df_tbl)
                if candidate_frames:
                    # Pick the largest
                    df_table = max(candidate_frames, key=lambda d: len(d))
                    if len(df_table) >= 10:
                        st.session_state["last_pdf_parser"] = "Table"
                        return df_table
    except Exception:
        pass

    # B) Text lines (regex)
    try:
        text_lines: List[str] = []
        if file_bytes is not None:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    txt = page.extract_text() or ""
                    if txt:
                        text_lines.extend(txt.splitlines())
        df_text = _parse_lines_to_df(text_lines)
        if not df_text.empty:
            st.session_state["last_pdf_parser"] = "Text"
            return df_text
    except Exception:
        pass

    # C) OCR fallback (only if text empty)
    if HAS_TESSERACT and HAS_PDF2IMAGE and file_bytes is not None:
        try:
            text_lines = _ocr_pdf_to_text_lines(file_bytes)
            df_ocr = _parse_lines_to_df(text_lines)
            if not df_ocr.empty:
                st.session_state["last_pdf_parser"] = "OCR"
                return df_ocr
        except Exception:
            pass

    # All strategies failed
    return pd.DataFrame()


# -----------------------
# UI Logic
# -----------------------

def read_csv_safely(uploaded_file) -> Optional[pd.DataFrame]:
    """Read a CSV with utf-8 fallback to latin1; returns DataFrame or None on failure."""
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin1")
        except Exception:
            return None


def merge_and_standardize(dfs: List[pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """Concat DataFrames row-wise, drop duplicates, detect and standardize columns.

    Returns standardized DataFrame and a list of warnings.
    """
    warns: List[str] = []

    if not dfs:
        return pd.DataFrame(), warns

    try:
        merged = pd.concat(dfs, axis=0, ignore_index=True)
        merged = merged.drop_duplicates()
    except Exception:
        return pd.DataFrame(), ["Failed to merge CSV files."]

    date_col, desc_col, amount_col = detect_columns(merged)

    if date_col is None:
        warns.append("Could not detect a date column. Trying best-effort parsing.")
    if desc_col is None:
        warns.append("Could not detect a description column. Using row index as description.")
    if amount_col is None:
        warns.append("Could not detect an amount/debit/credit column.")

    std, warns = quality_report_and_standardize(merged, date_col, desc_col, amount_col)
    return std, warns


# Session state keys
DF_STD_KEY = "df_standardized"
DF_CLEAN_KEY = "df_clean"
BY_CAT_KEY = "by_category"
BY_MONTH_KEY = "by_month"
TOTAL_EXP_KEY = "total_expenses"


def main() -> None:
    st.title("AI Personal Finance Analyzer")

    tab_upload, tab_explore, tab_insights, tab_reports, tab_about = st.tabs([
        "Upload",
        "Explore",
        "🧠 Insights (ML)",
        "Reports & Export",
        "About",
    ])

    # ---------------- CSV Tab ----------------
    with tab_upload:
        st.subheader("Upload Data")
        st.caption("Upload CSV files and/or PDFs. We'll parse, clean, and categorize your transactions.")
        csv_col, pdf_col = st.columns(2)
        with csv_col:
            uploaded_csvs = st.file_uploader(
                "Upload one or more CSV files",
                accept_multiple_files=True,
                type=["csv"],
                help="We will try to detect columns automatically.",
                key="csv_uploader",
            )
        with pdf_col:
            uploaded_pdfs = st.file_uploader(
                "Upload one or more PDF files",
                accept_multiple_files=True,
                type=["pdf"],
                help="Expected lines like: YYYY-MM-DD Description -45.60",
                key="pdf_uploader",
            )

        # Handle CSVs
        if uploaded_csvs:
            with st.spinner("Processing CSV uploads..."):
                df_raw = read_csv_any(uploaded_csvs)
                if df_raw is None or df_raw.empty:
                    st.warning("We couldn't read any rows from the CSV(s). Try a different file.")
                else:
                    df_mapped, mapping, used_manual = map_columns(df_raw)
                    df_std = standardize_transactions(df_mapped, mapping)
                    df_std = validate_std(df_std, ctx="standardized CSV table")
                    df_std = ensure_predicted_category(df_std)
                    # Save to session
                    st.session_state[DF_STD_KEY] = df_std
                    st.session_state[DF_CLEAN_KEY] = df_std
                    st.session_state["df_std"] = df_std
                    st.session_state["raw_df"] = df_raw
                    st.session_state["last_update_ts"] = pd.Timestamp.utcnow().isoformat()
                    st.success(f"Loaded {len(df_std):,} transactions. Go to Explore/Insights.")
                    with st.expander("Preview (first 10 rows)"):
                        st.dataframe(df_std.head(10))
                    st.caption(f"DEBUG: rows={len(df_std)} cols={list(df_std.columns)}")

        # Handle PDFs
        if uploaded_pdfs:
            pdf_dfs = []
            with st.spinner("Parsing PDFs…"):
                for f in uploaded_pdfs:
                    # Try OCR first
                    # Multi-strategy parse
                    df_pdf = parse_pdf_any(f)
                    parser_used = st.session_state.get("last_pdf_parser")
                    if parser_used == "Text":
                        st.info("Parsed PDF via text fallback.")
                    elif parser_used == "OCR":
                        st.info("Parsed PDF via OCR fallback.")
                        if not df_pdf.empty:
                            st.info("Parsed PDF via text fallback.")

                    if df_pdf.empty:
                        continue
                    pdf_dfs.append(df_pdf)

            if not pdf_dfs:
                st.warning("Couldn’t parse this PDF. Try a CSV export or another file.")
                st.stop()
            else:
                try:
                    df_raw_pdf = pd.concat(pdf_dfs, ignore_index=True)
                except Exception:
                    df_raw_pdf = pdf_dfs[0]

                # Prepare mapping for standardization
                df_mapped, mapping, used_manual = map_columns(df_raw_pdf)
                df_std = standardize_transactions(df_mapped, mapping)
                df_std = validate_std(df_std, ctx="standardized PDF table")
                df_std = ensure_predicted_category(df_std)

                # Save to session
                st.session_state[DF_STD_KEY] = df_std
                st.session_state[DF_CLEAN_KEY] = df_std
                st.session_state["df_std"] = df_std
                st.session_state["raw_df"] = df_raw_pdf
                st.session_state["last_update_ts"] = pd.Timestamp.utcnow().isoformat()
                st.success(f"Loaded {len(df_std):,} transactions. Go to Explore/Insights.")

                with st.expander("Preview (first 10 rows)"):
                    st.dataframe(df_std.head(10))
                st.caption(f"DEBUG: rows={len(df_std)} cols={list(df_std.columns)}")

    # ---------------- KPIs + Charts Tab ----------------
    with tab_explore:
        st.subheader("Explore")
        # Reset tip guard for this render pass
        st.session_state["tips_rendered"] = False
        df_clean = st.session_state.get("df_std")
        if df_clean is None or df_clean.empty:
            st.info("Upload data on the Upload tab to see analytics.")
            st.stop()
        df_clean = ensure_predicted_category(df_clean)
        # Thresholds from session
        contamination = st.session_state["anomaly_contamination"]
        top_share_thr = st.session_state["top_category_threshold"]
        mom_thr = st.session_state["mom_increase_threshold"]
        use_fallback = st.session_state["use_short_history_fallback"]
        min_hist = st.session_state["min_history_months"]

        by_cat = st.session_state.get(BY_CAT_KEY)
        by_month = st.session_state.get(BY_MONTH_KEY)

        st.caption(f"DEBUG: cols={list(df_clean.columns)} rows={len(df_clean)}")

        # Proceed with visuals using df_clean
        # KPI cards
        expenses_total = (-df_clean["Amount"].clip(upper=0)).sum()
        income_total = df_clean["Amount"].clip(lower=0).sum()
        net_total = income_total - expenses_total
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Expenses", f"${expenses_total:,.2f}")
        col2.metric("Income", f"${income_total:,.2f}")
        col3.metric("Transactions", f"{len(df_clean):,}")
        col4.metric("Net", f"${net_total:,.2f}")
        # Placeholders for anomalies and health score (computed in Insights)
        anomalies_placeholder = st.empty()
        health_placeholder = st.empty()

        # Category filter
        unique_cats = sorted(df_clean["PredictedCategory"].astype(str).unique())
        selected = st.multiselect("Filter categories", options=unique_cats, default=unique_cats)
        df_filtered = df_clean[df_clean["PredictedCategory"].astype(str).isin(selected)] if selected else df_clean

        # Charts
        total, by_cat_f, by_month_f = compute_kpis_and_groups(df_filtered)
        fig1, fig2 = render_charts(by_cat_f, by_month_f)
        left, right = st.columns(2)
        with left:
            st.pyplot(fig1, use_container_width=True)
        with right:
            st.pyplot(fig2, use_container_width=True)

        # Weekly spend chart
        st.markdown("**Weekly Spend Trend**")
        weekly = df_filtered[df_filtered["Amount"] < 0].copy()
        if not weekly.empty:
            weekly["Spend"] = weekly["Amount"].abs()
            weekly_group = weekly.groupby(weekly["Date"].dt.to_period("W").apply(lambda p: p.start_time))[ ["Spend"] ].sum().reset_index()
            figw, axw = plt.subplots(figsize=(8, 3))
            axw.plot(weekly_group["Date"].dt.strftime("%Y-%m-%d"), weekly_group["Spend"], marker="o")
            axw.set_title("Weekly Spend")
            axw.set_xlabel("Week Start")
            axw.set_ylabel("Spend")
            axw.tick_params(axis='x', rotation=30)
            st.pyplot(figw)
        else:
            st.info("No expense data to compute weekly trend.")

        # Smart tips with thresholds; guard by_category and use one-time renderer
        if by_cat_f is not None and not by_cat_f.empty:
            tips = generate_tips(df_clean, by_cat_f, by_month_f)
        else:
            tips = []
        if not st.session_state.get("tips_rendered", False):
            render_smart_tips(tips)
            st.session_state["tips_rendered"] = True
 
    # ---------------- Insights (ML) Tab ----------------
    with tab_insights:
        st.subheader("🧠 Insights (ML)")
        df_clean = st.session_state.get("df_std")
        if df_clean is None or df_clean.empty:
            st.info("Upload data on the Upload tab to see analytics.")
            st.stop()
        df_clean = ensure_predicted_category(df_clean)
        # Sidebar controls (persistent)
        with st.sidebar:
            st.caption(f"Version: {st.session_state['version_label']}")
            st.slider("Anomaly contamination", 0.01, 0.20, key="anomaly_contamination")
            st.slider("Top-category threshold", 0.10, 0.80, key="top_category_threshold")
            st.slider("MoM increase threshold", 0.05, 0.60, key="mom_increase_threshold")
            with st.expander("Advanced settings", expanded=False):
                st.checkbox("Use fallback when series too short", key="use_short_history_fallback")
                st.number_input("Min history for ARIMA (months)", 3, 24, key="min_history_months")
            st.markdown("---")
            st.button("Re-run Analysis", key="btn_rerun")
            st.button("Clear Uploads", key="btn_clear")
            # Button wiring
            if st.session_state.get("btn_clear"):
                st.session_state["df_std"] = None
                st.experimental_set_query_params()
            # btn_rerun is a no-op, kept for parity; analytics use current state
            _ = st.session_state.get("btn_rerun")

        # Read thresholds for this run
        contamination = st.session_state["anomaly_contamination"]
        top_share_thr = st.session_state["top_category_threshold"]
        mom_thr = st.session_state["mom_increase_threshold"]
        use_fallback = st.session_state["use_short_history_fallback"]
        min_hist = st.session_state["min_history_months"]

        # Anomaly Detection
        st.markdown("**Anomaly Detection**")
        df_anom = detect_anomalies(df_clean, contamination=float(contamination))
        flagged = df_anom[df_anom["IsAnomaly"]]
        if not flagged.empty:
            st.dataframe(flagged.sort_values("AnomalyScore").head(20))
        else:
            st.info("No anomalies detected with current data.")

        # Monthly Expense Forecast
        st.markdown("**Monthly Expense Forecast (next 1–3 months)**")
        fc = forecast_monthly_spend(df_clean, steps=3, use_fallback_if_short=use_fallback, min_history_months=int(min_hist))
        if not fc.empty:
            fig_fc, ax_fc = plt.subplots(figsize=(6, 3))
            ax_fc.plot(fc["YearMonth"].astype(str), fc["PredictedSpend"].values, marker="o")
            ax_fc.set_title("Forecasted Monthly Spend")
            ax_fc.set_xlabel("Year-Month")
            ax_fc.set_ylabel("Spend")
            ax_fc.tick_params(axis='x', rotation=30)
            st.pyplot(fig_fc)
            if len(monthly_agg(df_clean)) < int(min_hist):
                st.info("Using baseline due to short history.")
        else:
            st.info("Not enough data to forecast monthly spend.")

        # Overspending Risk Probability
        st.markdown("**Overspending Risk Probability**")
        prob = overspending_risk_probability(df_clean)
        st.metric("Overspending Risk", f"{prob*100:.0f}%")
        st.caption("Estimated from next-month spend forecast vs income and spend volatility.")

        # Financial Health Score
        st.markdown("**Financial Health Score**")
        score = financial_health_score(df_clean)
        st.metric("Health Score", f"{score}/100")
        interp = (
            "Good" if score >= 80 else ("Caution" if score >= 50 else "Risky")
        )
        st.caption(f"Interpretation: {interp}")

        # Short-Term Spending Forecast (14 days)
        st.markdown("**Short-Term Spending Forecast (14 days)**")
        stf = short_term_forecast(df_clean, horizon_days=14, use_fallback_if_short=use_fallback)
        if not stf.empty:
            st.dataframe(stf)
            fig_st, ax_st = plt.subplots(figsize=(6, 3))
            ax_st.plot(stf["Date"].dt.strftime("%Y-%m-%d"), stf["PredictedSpend"].values, marker="o")
            ax_st.set_title("Next 14 Days Predicted Spend")
            ax_st.set_xlabel("Date")
            ax_st.set_ylabel("Spend")
            ax_st.tick_params(axis='x', rotation=45)
            st.pyplot(fig_st)
        else:
            st.info("Not enough recent expense data to generate a short-term forecast.")
 
    # ---------------- Reports & Export Tab ----------------
    with tab_reports:
        st.subheader("Download Cleaned CSV")
        df_clean = st.session_state.get(DF_CLEAN_KEY)
        if df_clean is None or df_clean.empty:
            st.info("Nothing to download yet. Upload CSVs or PDFs first.")
        else:
            csv_bytes = df_clean.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download cleaned CSV",
                data=csv_bytes,
                file_name="cleaned_transactions.csv",
                mime="text/csv",
            )
 
    # ---------------- Sample PDFs Section ----------------
    with tab_reports:
        st.subheader("Generate Sample PDFs (for testing)")
        n_pdfs = st.number_input("Number of PDFs", min_value=1, max_value=10, value=3)
        if st.button("Generate Sample PDF Dataset"):
            with st.spinner("Generating synthetic statements..."):
                out_dir, zip_path = generate_fake_statements(n_pdfs=int(n_pdfs))
            st.success("Generated!")

            # Offer ZIP for download
            try:
                with open(zip_path, "rb") as f:
                    zip_bytes = f.read()
                st.download_button(
                    label=f"Download {out_dir}.zip",
                    data=zip_bytes,
                    file_name=f"{out_dir}.zip",
                    mime="application/zip",
                )
            except Exception:
                st.warning("Failed to load ZIP for download.")

    # ---------------- About Tab ----------------
    with tab_about:
        st.subheader("About this project")
        st.markdown("""
**AI Personal Finance Analyzer** helps students and young professionals understand spending in minutes.

**What it does**
- Upload bank statements (CSV or PDF). The app auto-extracts, cleans, and standardizes transactions.
- Categorizes expenses and visualizes trends (category bars, monthly & weekly spend).
- **ML features:** anomaly detection (Isolation Forest), 1–3 month spend forecast (ARIMA with fallback for short history), 14-day short-term forecast, overspending risk %, and a financial health score.

**Tech stack**
- Streamlit, pandas, scikit-learn, statsmodels (ARIMA), pdfplumber (PDF text), optional OCR fallback.
- Deployed on Streamlit Cloud; source on GitHub.

**Business model**
- Freemium: 3 uploads/month with basic insights.
- Premium: unlimited uploads, deeper analytics, exportable reports, and personalized tips.

**Privacy**
- Data stays in your session; you can download the cleaned CSV and clear uploads anytime.

**Next steps**
- Stronger OCR for scanned PDFs, improved categorization (few-shot model), budgeting goals & alerts, and bank API integrations.
        """)


if __name__ == "__main__":
    main()