
# ============================================================
# AI-13 | INVENTORY REORDER ADVISOR
# Built with Python, Streamlit, Pandas, NumPy and Groq API
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import json
import io
import re
from groq import Groq

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Inventory Reorder Advisor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CUSTOM NOTCH-STYLE UI
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #172554 0%, transparent 30%),
        radial-gradient(circle at 90% 10%, #312e81 0%, transparent 25%),
        #080d1a;
    color: #f8fafc;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #26334f;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.hero {
    background: linear-gradient(120deg, #172554, #312e81, #4c1d95);
    padding: 30px;
    border-radius: 22px;
    border: 1px solid #475569;
    position: relative;
    overflow: hidden;
    margin-bottom: 25px;
}

.hero:before {
    content: "";
    position: absolute;
    top: -55px;
    right: 12%;
    width: 180px;
    height: 180px;
    border: 25px solid rgba(255,255,255,0.06);
    border-radius: 50%;
}

.hero h1 {
    font-size: 34px;
    font-weight: 900;
    color: white;
    margin: 0;
}

.hero p {
    color: #c7d2fe;
    font-size: 14px;
    margin-top: 10px;
}

.notch {
    display: inline-block;
    background: #080d1a;
    color: #a5b4fc;
    padding: 7px 18px;
    border-radius: 0 0 14px 14px;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 800;
    margin-bottom: 16px;
}

.metric-card {
    background: linear-gradient(145deg, #17233c, #10182b);
    border: 1px solid #334155;
    border-radius: 17px;
    padding: 20px;
    min-height: 125px;
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: white;
    font-size: 29px;
    font-weight: 900;
    margin-top: 10px;
}

.metric-icon {
    font-size: 22px;
}

.section-title {
    color: #c4b5fd;
    font-size: 20px;
    font-weight: 800;
    margin-top: 28px;
    margin-bottom: 15px;
}

.info-card {
    background: #111c31;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 15px;
}

.email-card {
    background: #111c31;
    border: 1px solid #475569;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
}

.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 800;
    min-height: 43px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: 1px solid #a5b4fc;
}

.stDownloadButton > button {
    background: #0f766e;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 13px;
    overflow: hidden;
}

div[data-testid="stFileUploader"] {
    background: #111c31;
    border: 1px dashed #6366f1;
    border-radius: 15px;
    padding: 15px;
}

.small-note {
    color: #94a3b8;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. REQUIRED CSV COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "sku",
    "product_name",
    "supplier",
    "stock_on_hand",
    "avg_daily_sales",
    "lead_time_days",
    "unit_cost"
]

NUMERIC_COLUMNS = [
    "stock_on_hand",
    "avg_daily_sales",
    "lead_time_days",
    "unit_cost"
]

MODEL_NAME = "llama-3.3-70b-versatile"


# ============================================================
# 4. HEADER
# ============================================================

st.markdown("""
<div class="hero">

    <div class="notch">AI POWERED INVENTORY MANAGEMENT</div>

    <h1>📦 Inventory Reorder Advisor</h1>

    <p>
        Intelligent stock monitoring | Predictive reorder analysis |
        AI-generated supplier purchase requests
    </p>

    <p>
        Powered by Python · Pandas · Streamlit · Groq AI
    </p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def show_metric(label, value, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def validate_inventory(df):

    if df is None or df.empty:
        raise ValueError("The uploaded CSV file is empty.")

    df.columns = df.columns.str.strip()

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Check empty text fields
    text_columns = ["sku", "product_name", "supplier"]

    for col in text_columns:

        df[col] = df[col].astype("string").str.strip()

        if df[col].isna().any() or (df[col] == "").any():
            raise ValueError(
                f"Empty values found in {col} column."
            )

    # Convert numeric fields
    for col in NUMERIC_COLUMNS:

        original = df[col].copy()

        converted = pd.to_numeric(original, errors="coerce")

        if converted.isna().any():
            raise ValueError(
                f"Invalid or empty numeric values found in {col}."
            )

        if not np.isfinite(converted.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Non-finite numeric values found in {col}."
            )

        df[col] = converted

    # Business validation
    if (df["avg_daily_sales"] < 0).any():
        raise ValueError("Average daily sales cannot be negative.")

    if (df["lead_time_days"] <= 0).any():
        raise ValueError("Lead time must be greater than zero.")

    if (df["unit_cost"] < 0).any():
        raise ValueError("Unit cost cannot be negative.")

    if df["sku"].duplicated().any():
        raise ValueError("Duplicate SKU values found.")

    return df


# ============================================================
# 6. INVENTORY CALCULATION USING PANDAS
# ============================================================

def calculate_reorder(df):

    result = df.copy()

    # Negative stock is a data error
    result["data_status"] = np.where(
        result["stock_on_hand"] < 0,
        "DATA ERROR",
        "VALID"
    )

    # Days of stock left
    result["days_of_stock_left"] = np.nan

    positive_sales = result["avg_daily_sales"] > 0

    result.loc[
        positive_sales,
        "days_of_stock_left"
    ] = (
        result.loc[positive_sales, "stock_on_hand"]
        / result.loc[positive_sales, "avg_daily_sales"]
    )

    # Zero daily sales: stock duration is undefined
    zero_sales = result["avg_daily_sales"] == 0

    result.loc[
        zero_sales,
        "days_of_stock_left"
    ] = np.inf

    # Reorder quantity:
    # Demand during lead time minus existing stock
    calculated_quantity = np.ceil(
        (
            result["avg_daily_sales"]
            * result["lead_time_days"]
        )
        - result["stock_on_hand"]
    ).clip(lower=0)

    result["reorder_quantity"] = calculated_quantity.astype(int)

    # Do not generate normal reorder recommendations
    # for negative stock or zero-sales records.
    invalid_records = (
        (result["stock_on_hand"] < 0)
        | (result["avg_daily_sales"] == 0)
    )

    result.loc[
        invalid_records,
        "reorder_quantity"
    ] = 0

    # Reorder cost is calculated only with Pandas
    result["reorder_cost"] = (
        result["reorder_quantity"] * result["unit_cost"]
    ).round(2)

    # Reorder flag
    result["reorder_required"] = (
        (result["days_of_stock_left"] < result["lead_time_days"])
        & (result["data_status"] == "VALID")
        & (result["avg_daily_sales"] > 0)
    )

    # Urgency levels
    result["urgency"] = "NORMAL"

    result.loc[
        result["reorder_required"]
        & (
            result["days_of_stock_left"]
            <= result["lead_time_days"] * 0.5
        ),
        "urgency"
    ] = "CRITICAL"

    result.loc[
        result["reorder_required"]
        & (
            result["days_of_stock_left"]
            > result["lead_time_days"] * 0.5
        ),
        "urgency"
    ] = "HIGH"

    result.loc[
        result["data_status"] == "DATA ERROR",
        "urgency"
    ] = "DATA ERROR"

    result.loc[
        zero_sales,
        "urgency"
    ] = "NO SALES"

    return result


# ============================================================
# 7. GROQ API CONNECTION
# ============================================================

def get_groq_client():

    try:
        api_key = st.secrets.get("GROQ_API_KEY", "")

    except Exception:
        api_key = ""

    if not api_key:
        return None

    return Groq(
        api_key=api_key,
        timeout=45.0,
        max_retries=2
    )


# ============================================================
# 8. GENERATE SUPPLIER PURCHASE REQUEST EMAILS
# ============================================================

def generate_supplier_emails(client, reorder_df):

    emails = []

    supplier_groups = reorder_df.groupby(
        "supplier",
        sort=True
    )

    for supplier, group in supplier_groups:

        # Send only product identification to AI.
        # Python inserts all quantities and costs later.
        product_names = [
            {
                "sku": str(row["sku"]),
                "product_name": str(row["product_name"])
            }
            for _, row in group.iterrows()
        ]

        prompt = f"""
You are a professional purchasing assistant.

Write a polite and professional purchase request email
to the supplier named: {supplier}.

Products requested:
{json.dumps(product_names, ensure_ascii=False)}

Return ONLY a valid JSON object with exactly these keys:

{{
    "supplier": "{supplier}",
    "subject": "Professional email subject",
    "body": "Email introduction and purchase request wording"
}}

RULES:
1. Do not invent quantities.
2. Do not invent prices or costs.
3. Do not include numerical reorder quantities.
4. Do not include numerical cost values.
5. Do not add products that are not listed.
6. Write concise and professional email wording.
7. Return valid JSON only.
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write professional supplier emails. "
                        "Return valid JSON only."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=700,
            response_format={"type": "json_object"}
        )

        response_text = response.choices[0].message.content

        if not response_text:
            raise ValueError(
                f"Empty AI response for supplier {supplier}."
            )

        ai_data = json.loads(response_text)

        if not isinstance(ai_data, dict):
            raise ValueError("AI returned an invalid JSON object.")

        if not all(
            key in ai_data
            for key in ["supplier", "subject", "body"]
        ):
            raise ValueError(
                f"AI JSON is missing required fields for {supplier}."
            )

        if not all(
            isinstance(ai_data[key], str)
            and ai_data[key].strip()
            for key in ["supplier", "subject", "body"]
        ):
            raise ValueError(
                f"AI returned invalid email fields for {supplier}."
            )

        # Verify supplier identity
        if ai_data["supplier"].strip() != str(supplier):
            raise ValueError(
                f"Supplier mismatch in AI response for {supplier}."
            )

        # Python inserts exact quantities and costs.
        # These figures are never generated by AI.
        item_lines = []

        for _, row in group.iterrows():

            item_lines.append(
                f"- {row['product_name']} "
                f"(SKU: {row['sku']}) | "
                f"Quantity: {int(row['reorder_quantity'])} units | "
                f"Unit cost: INR {row['unit_cost']:,.2f} | "
                f"Total: INR {row['reorder_cost']:,.2f}"
            )

        total_cost = float(group["reorder_cost"].sum())

        exact_details = (
            "\n\nRequested items:\n"
            + "\n".join(item_lines)
            + f"\n\nTotal purchase request: INR {total_cost:,.2f}"
        )

        final_body = (
            ai_data["body"].strip()
            + exact_details
            + "\n\nPlease confirm availability and expected delivery. "
            "This is a draft for manager review."
        )

        emails.append({
            "supplier": str(supplier),
            "subject": ai_data["subject"].strip(),
            "body": final_body
        })

    return emails


# ============================================================
# 9. AI PRIORITY SUMMARY
# ============================================================

def generate_priority_summary(client, reorder_df):

    summary_data = reorder_df[
        [
            "sku",
            "product_name",
            "days_of_stock_left",
            "lead_time_days",
            "urgency"
        ]
    ].copy()

    summary_data["days_of_stock_left"] = (
        summary_data["days_of_stock_left"]
        .replace(np.inf, "No sales")
        .round(2)
    )

    prompt = f"""
You are an inventory management analyst.

Analyze these Python-calculated inventory results:

{summary_data.to_json(orient="records")}

Write a short priority summary explaining:

1. Which products are most urgent.
2. Why their stock may run out before delivery.
3. Which products should be reviewed first.

Rules:
- Use only the supplied information.
- Do not invent quantities or costs.
- Do not change calculated values.
- Clearly distinguish critical and high urgency.
- Mention data errors separately if any are present.
- Keep the summary professional and concise.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional inventory analyst. "
                    "Never invent inventory facts."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=500
    )

    result = response.choices[0].message.content

    if not result or not result.strip():
        raise ValueError("AI returned an empty priority summary.")

    return result.strip()


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 📦 STOCK CONTROL")

    st.markdown("---")

    st.markdown("### Navigation")

    st.markdown("""
    - 🏠 Dashboard
    - 📊 Inventory Analysis
    - 🚨 Reorder Alerts
    - 🤖 AI Purchase Requests
    - 📥 Export Reports
    """)

    st.markdown("---")

    st.markdown("### Data source")

    st.caption(
        "Upload your inventory CSV or use the generated sample dataset."
    )

    uploaded_file = st.file_uploader(
        "Upload inventory CSV",
        type=["csv"],
        help="CSV must contain all seven required columns."
    )

    use_sample = st.checkbox(
        "Use generated sample inventory",
        value=uploaded_file is None
    )

    st.markdown("---")

    st.markdown("### AI Engine")

    st.markdown(
        f"**Provider:** Groq API  \n"
        f"**Model:** `{MODEL_NAME}`"
    )

    st.markdown("---")

    st.caption("AI-13 | Generative AI Mini Project")


# ============================================================
# 11. LOAD INVENTORY DATA
# ============================================================

df = None

try:

    if uploaded_file is not None and not use_sample:

        df = pd.read_csv(uploaded_file)

        st.success("Uploaded inventory CSV selected.")

    elif use_sample:

        df = pd.read_csv("data/inventory.csv")

        st.info("Using generated sample inventory.")

    else:

        st.warning("Please upload a CSV or select sample inventory.")
        st.stop()

except FileNotFoundError:

    st.error(
        "Sample dataset not found. "
        "Run 'python generate.py' to create data/inventory.csv."
    )
    st.stop()

except pd.errors.EmptyDataError:

    st.error("The uploaded CSV contains no data.")
    st.stop()

except UnicodeDecodeError:

    st.error("Unable to read the CSV encoding.")
    st.stop()

except pd.errors.ParserError:

    st.error("Invalid CSV format. Please check your file.")
    st.stop()

except Exception as error:

    st.error(f"Unable to load inventory: {error}")
    st.stop()


# ============================================================
# 12. VALIDATE AND CALCULATE INVENTORY
# ============================================================

try:

    validated_df = validate_inventory(df)

    inventory_df = calculate_reorder(validated_df)

except Exception as error:

    st.error(f"Inventory validation failed: {error}")
    st.stop()


# ============================================================
# 13. METRICS
# ============================================================

total_products = len(inventory_df)

reorder_items = inventory_df[
    inventory_df["reorder_required"]
]

critical_items = inventory_df[
    inventory_df["urgency"] == "CRITICAL"
]

high_items = inventory_df[
    inventory_df["urgency"] == "HIGH"
]

supplier_count = inventory_df[
    inventory_df["reorder_required"]
]["supplier"].nunique()

total_reorder_cost = reorder_items["reorder_cost"].sum()

data_errors = (
    inventory_df["data_status"] == "DATA ERROR"
).sum()

st.markdown(
    '<div class="section-title">⚡ LIVE INVENTORY OVERVIEW</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    show_metric("Total Products", total_products, "📦")

with col2:
    show_metric("Reorder Required", len(reorder_items), "🚨")

with col3:
    show_metric("Critical Items", len(critical_items), "🔴")

with col4:
    show_metric("Suppliers", supplier_count, "🏭")


col5, col6, col7 = st.columns(3)

with col5:
    show_metric(
        "High Priority",
        len(high_items),
        "🟠"
    )

with col6:
    show_metric(
        "Estimated Reorder Cost",
        f"₹{total_reorder_cost:,.2f}",
        "💰"
    )

with col7:
    show_metric(
        "Data Errors",
        int(data_errors),
        "⚠️"
    )


# ============================================================
# 14. DATA QUALITY ALERTS
# ============================================================

st.markdown(
    '<div class="section-title">🔍 DATA QUALITY CHECK</div>',
    unsafe_allow_html=True
)

if data_errors > 0:

    st.warning(
        f"{data_errors} record(s) contain negative stock. "
        "These records are excluded from normal reorder recommendations."
    )

zero_sales_count = (
    inventory_df["avg_daily_sales"] == 0
).sum()

if zero_sales_count > 0:

    st.info(
        f"{zero_sales_count} product(s) have zero average daily sales. "
        "Their days of stock are undefined and they are not automatically reordered."
    )

if data_errors == 0 and zero_sales_count == 0:

    st.success("No negative stock or zero-sales records detected.")


# ============================================================
# 15. INVENTORY PREVIEW
# ============================================================

st.markdown(
    '<div class="section-title">📊 INVENTORY DATABASE</div>',
    unsafe_allow_html=True
)

with st.expander("View complete inventory dataset", expanded=True):

    st.dataframe(
        validated_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 16. INVENTORY FILTERS
# ============================================================

st.markdown(
    '<div class="section-title">🔎 INVENTORY FILTERS</div>',
    unsafe_allow_html=True
)

filter1, filter2, filter3 = st.columns(3)

with filter1:

    selected_supplier = st.selectbox(
        "Select Supplier",
        ["All Suppliers"]
        + sorted(inventory_df["supplier"].unique().tolist())
    )

with filter2:

    selected_urgency = st.selectbox(
        "Select Urgency",
        ["All", "CRITICAL", "HIGH", "NORMAL", "DATA ERROR", "NO SALES"]
    )

with filter3:

    search_text = st.text_input(
        "Search SKU or Product",
        placeholder="Enter product name or SKU..."
    )

filtered_df = inventory_df.copy()

if selected_supplier != "All Suppliers":

    filtered_df = filtered_df[
        filtered_df["supplier"] == selected_supplier
    ]

if selected_urgency != "All":

    filtered_df = filtered_df[
        filtered_df["urgency"] == selected_urgency
    ]

if search_text:

    search_mask = (
        filtered_df["sku"].str.contains(
            search_text, case=False, na=False
        )
        |
        filtered_df["product_name"].str.contains(
            search_text, case=False, na=False
        )
    )

    filtered_df = filtered_df[search_mask]


# ============================================================
# 17. REORDER RECOMMENDATION TABLE
# ============================================================

st.markdown(
    '<div class="section-title">🚨 REORDER RECOMMENDATIONS</div>',
    unsafe_allow_html=True
)

display_df = filtered_df.copy()

display_df["days_of_stock_left"] = (
    display_df["days_of_stock_left"]
    .replace(np.inf, np.nan)
    .round(2)
)

display_df["reorder_cost"] = (
    display_df["reorder_cost"].round(2)
)

st.dataframe(
    display_df[
        [
            "sku",
            "product_name",
            "supplier",
            "stock_on_hand",
            "avg_daily_sales",
            "lead_time_days",
            "days_of_stock_left",
            "reorder_quantity",
            "unit_cost",
            "reorder_cost",
            "urgency"
        ]
    ],
    use_container_width=True,
    hide_index=True,
    column_config={
        "days_of_stock_left": st.column_config.NumberColumn(
            "Days Left",
            format="%.2f"
        ),
        "unit_cost": st.column_config.NumberColumn(
            "Unit Cost (₹)",
            format="₹%.2f"
        ),
        "reorder_cost": st.column_config.NumberColumn(
            "Reorder Cost (₹)",
            format="₹%.2f"
        ),
        "urgency": st.column_config.TextColumn(
            "Urgency"
        )
    }
)

st.caption(
    "Days left is undefined for zero-sales records. "
    "Those records are shown as blank in the table."
)


# ============================================================
# 18. SUPPLIER-WISE GROUPING
# ============================================================

st.markdown(
    '<div class="section-title">🏭 SUPPLIER-WISE REORDER SUMMARY</div>',
    unsafe_allow_html=True
)

if not reorder_items.empty:

    supplier_summary = (
        reorder_items.groupby("supplier")
        .agg(
            Products=("sku", "count"),
            Total_Quantity=("reorder_quantity", "sum"),
            Total_Cost=("reorder_cost", "sum")
        )
        .reset_index()
    )

    supplier_summary["Total_Cost"] = (
        supplier_summary["Total_Cost"].round(2)
    )

    st.dataframe(
        supplier_summary,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No valid reorder recommendations available.")


# ============================================================
# 19. DOWNLOAD REORDER CSV
# ============================================================

st.markdown(
    '<div class="section-title">📥 EXPORT INVENTORY REPORT</div>',
    unsafe_allow_html=True
)

csv_data = inventory_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Complete Reorder Analysis CSV",
    data=csv_data,
    file_name="inventory_reorder_analysis.csv",
    mime="text/csv",
    use_container_width=True
)


# ============================================================
# 20. GROQ AI PURCHASE REQUEST SECTION
# ============================================================

st.markdown(
    '<div class="section-title">🤖 GROQ AI PURCHASE REQUEST CENTER</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="info-card">
    <h3>✉️ Intelligent Supplier Communication</h3>
    <p>
        Generate professional supplier-wise purchase request emails
        and an AI-generated priority summary.
    </p>
    <p class="small-note">
        AI generates the email wording only. All reorder quantities
        and purchase costs are calculated and inserted by Python.
    </p>
</div>
""", unsafe_allow_html=True)


client = get_groq_client()

if client is None:

    st.warning(
        "Groq API key not found. Add GROQ_API_KEY to "
        ".streamlit/secrets.toml and restart the application."
    )

elif reorder_items.empty:

    st.info(
        "No valid reorder items found. AI purchase requests cannot be generated."
    )

else:

    if st.button(
        "✨ Generate AI Purchase Requests",
        use_container_width=True
    ):

        with st.spinner(
            "Groq AI is preparing supplier-wise purchase requests..."
        ):

            try:

                generated_emails = generate_supplier_emails(
                    client,
                    reorder_items
                )

                st.session_state["generated_emails"] = (
                    generated_emails
                )

                st.session_state["email_source_signature"] = (
                    tuple(
                        reorder_items[
                            [
                                "sku",
                                "supplier",
                                "reorder_quantity",
                                "unit_cost"
                            ]
                        ].itertuples(index=False, name=None)
                    )
                )

                st.success(
                    f"{len(generated_emails)} supplier email(s) generated successfully!"
                )

            except Exception as error:

                st.session_state.pop("generated_emails", None)

                st.error(
                    f"Unable to generate supplier emails: {error}"
                )

        # Generate priority summary separately
        with st.spinner("Preparing inventory priority summary..."):

            try:

                priority_summary = generate_priority_summary(
                    client,
                    inventory_df
                )

                st.session_state["priority_summary"] = (
                    priority_summary
                )

                st.success("Priority summary generated.")

            except Exception as error:

                st.session_state.pop("priority_summary", None)

                st.error(
                    f"Priority summary generation failed: {error}"
                )


# ============================================================
# 21. DISPLAY GENERATED EMAILS
# ============================================================

current_signature = tuple(
    reorder_items[
        [
            "sku",
            "supplier",
            "reorder_quantity",
            "unit_cost"
        ]
    ].itertuples(index=False, name=None)
)

saved_signature = st.session_state.get(
    "email_source_signature"
)

saved_emails = st.session_state.get(
    "generated_emails", []
)

if saved_emails and saved_signature == current_signature:

    st.markdown(
        '<div class="section-title">📨 GENERATED SUPPLIER EMAILS</div>',
        unsafe_allow_html=True
    )

    for index, email in enumerate(saved_emails, start=1):

        with st.expander(
            f"✉️ {index}. {email['supplier']} — Purchase Request",
            expanded=True
        ):

            st.markdown(
                f"**To:** {email['supplier']}"
            )

            st.markdown(
                f"**Subject:** {email['subject']}"
            )

            st.text_area(
                "Email Draft",
                value=email["body"],
                height=280,
                key=f"email_body_{index}"
            )

            st.download_button(
                label="Download This Email",
                data=(
                    f"Supplier: {email['supplier']}\n"
                    f"Subject: {email['subject']}\n\n"
                    f"{email['body']}"
                ),
                file_name=(
                    f"purchase_request_{index}.txt"
                ),
                mime="text/plain",
                key=f"download_email_{index}"
            )

    # Download all supplier emails as JSON
    email_json = json.dumps(
        saved_emails,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="⬇️ Download All Supplier Emails (JSON)",
        data=email_json,
        file_name="supplier_purchase_requests.json",
        mime="application/json",
        use_container_width=True
    )

elif saved_emails:

    st.info(
        "The inventory selection has changed. "
        "Generate the AI purchase requests again."
    )


# ============================================================
# 22. DISPLAY AI PRIORITY SUMMARY
# ============================================================

priority_summary = st.session_state.get(
    "priority_summary"
)

if priority_summary:

    st.markdown(
        '<div class="section-title">🧠 AI INVENTORY PRIORITY INSIGHTS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="info-card">
            <h3>📌 Inventory Analyst Report</h3>
            {priority_summary.replace(chr(10), '<br>')}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 23. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px;">

    <h4 style="color:#a5b4fc;">
        📦 INVENTORY REORDER ADVISOR
    </h4>

    <p style="color:#94a3b8; font-size:12px;">
        AI-13 Generative AI Mini Project
    </p>

    <p style="color:#64748b; font-size:11px;">
        Built using Python | Pandas | NumPy | Streamlit | Groq API
    </p>

    <p style="color:#64748b; font-size:11px;">
        AI-generated emails are drafts and must be reviewed
        by the store manager before sending.
    </p>

</div>
""", unsafe_allow_html=True)
