import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


MODEL_NAME = "llama-3.3-70b-versatile"
REQUIRED_COLUMNS = [
    "sku",
    "product_name",
    "supplier",
    "stock_on_hand",
    "avg_daily_sales",
    "lead_time_days",
]
NUMERIC_COLUMNS = ["stock_on_hand", "avg_daily_sales", "lead_time_days"]
DISPLAY_COLUMNS = [
    "sku",
    "product_name",
    "supplier",
    "stock_on_hand",
    "avg_daily_sales",
    "lead_time_days",
    "days_of_stock_left",
    "reorder_quantity",
    "urgency",
]


def get_api_key():
    load_dotenv(Path(__file__).with_name(".env"))
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key.strip()

    try:
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except (KeyError, FileNotFoundError):
        return ""


def read_inventory(source):
    try:
        return pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as error:
        st.error(f"Could not read the CSV file: {error}")
        return None


def prepare_inventory(raw_data):
    if raw_data is None:
        return None, None

    data = raw_data.copy()
    data.columns = data.columns.astype(str).str.strip()
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        st.error("CSV is missing required columns: " + ", ".join(missing_columns))
        return None, None
    if data.empty:
        st.error("The CSV has headers but contains no inventory rows.")
        return None, None

    for column in ("sku", "product_name", "supplier"):
        data[column] = data[column].fillna("").astype(str).str.strip()
    invalid_rows = (
        data["sku"].eq("")
        | data["product_name"].eq("")
        | data["supplier"].eq("")
    )

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        invalid_rows |= data[column].isna() | ~np.isfinite(data[column])

    negative_stock = data["stock_on_hand"].lt(0)
    negative_sales = data["avg_daily_sales"].lt(0)
    negative_lead_time = data["lead_time_days"].lt(0)
    if negative_stock.any():
        st.error(
            f"{int(negative_stock.sum())} row(s) have negative stock, which is a data error. "
            "Those rows are excluded from reorder calculations."
        )
    if negative_sales.any() or negative_lead_time.any():
        st.error(
            "Negative average daily sales or lead time values are invalid. "
            "Those rows are excluded from reorder calculations."
        )

    invalid_rows |= negative_stock | negative_sales | negative_lead_time
    invalid = data.loc[invalid_rows].copy()
    valid = data.loc[~invalid_rows].copy()

    if valid.empty:
        st.error("No valid inventory rows remain after data validation.")
        return None, invalid

    valid["days_of_stock_left"] = valid["stock_on_hand"].div(
        valid["avg_daily_sales"].where(valid["avg_daily_sales"].gt(0))
    )
    lead_time_demand = valid["avg_daily_sales"].mul(valid["lead_time_days"])
    valid["reorder_quantity"] = (
        lead_time_demand.sub(valid["stock_on_hand"])
        .clip(lower=0)
        .apply(math.ceil)
        .astype("int64")
    )
    return valid, invalid


def get_reorder_rows(inventory):
    needs_reorder = (
        inventory["days_of_stock_left"].notna()
        & inventory["days_of_stock_left"].lt(inventory["lead_time_days"])
    )
    flagged = inventory.loc[needs_reorder].copy()
    flagged["urgency"] = "Reorder"
    flagged.loc[flagged["days_of_stock_left"].le(1), "urgency"] = "Critical"
    high_priority = (
        flagged["days_of_stock_left"].gt(1)
        & flagged["days_of_stock_left"].le(flagged["lead_time_days"].div(2))
    )
    flagged.loc[high_priority, "urgency"] = "High"
    return flagged.sort_values(
        ["days_of_stock_left", "supplier", "sku"], kind="stable"
    )


def ask_groq(client, prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Follow the user prompt exactly. Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    content = response.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The AI returned an empty response.")
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("The AI response must be a JSON object.")
    return result


def make_priority_summary(client, flagged):
    prompt_template = (Path(__file__).parent / "prompts" / "priority_summary.txt").read_text(
        encoding="utf-8"
    )
    prompt_rows = (
        flagged[["sku", "product_name", "days_of_stock_left", "lead_time_days", "urgency"]]
        .head(10)
        .round({"days_of_stock_left": 2, "lead_time_days": 2})
        .to_dict(orient="records")
    )
    result = ask_groq(client, prompt_template.format(rows_json=json.dumps(prompt_rows)))
    summary = result.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("The AI response did not contain a usable summary.")
    return summary.strip()


def make_supplier_email(client, supplier, supplier_rows):
    prompt_template = (Path(__file__).parent / "prompts" / "supplier_email.txt").read_text(
        encoding="utf-8"
    )
    products = supplier_rows[["product_name"]].drop_duplicates().to_dict(orient="records")
    prompt = prompt_template.format(
        supplier=json.dumps(supplier),
        products_json=json.dumps(products),
    )
    result = ask_groq(client, prompt)
    if result.get("supplier") != supplier:
        raise ValueError("The AI response supplier did not match the requested supplier.")
    subject = result.get("subject")
    draft_body = result.get("body")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("The AI response did not contain a usable subject.")
    if not isinstance(draft_body, str) or not draft_body.strip():
        raise ValueError("The AI response did not contain a usable email body.")

    item_lines = [
        f"- {row.sku} | {row.product_name}: {int(row.reorder_quantity)} units"
        for row in supplier_rows.itertuples()
    ]
    body = (
        f"Hello {supplier} team,\n\n"
        f"{draft_body.strip()}\n\n"
        "Requested items:\n"
        + "\n".join(item_lines)
        + "\n\nPlease confirm availability and the expected delivery date.\n\n"
        "Best regards,\nInventory Team"
    )
    return {"supplier": supplier, "subject": subject.strip(), "body": body}


def style_urgency(row):
    colors = {
        "Critical": "background-color: #ffd6d6; color: #7a1010",
        "High": "background-color: #ffebc2; color: #694300",
        "Reorder": "background-color: #fff8cc; color: #5c5100",
    }
    color = colors.get(row["urgency"], "")
    return [color] * len(row)


st.set_page_config(page_title="Inventory Reorder Assistant", layout="wide")
st.title("Inventory Reorder Assistant")
st.caption(
    "Upload inventory to calculate lead-time reorder quantities and draft supplier emails. "
    "Review every draft before sending."
)

uploaded_file = st.file_uploader("Upload an inventory CSV", type=["csv"])
if uploaded_file is None:
    sample_path = Path(__file__).parent / "data" / "inventory.csv"
    st.info("Showing the bundled sample inventory. Upload a CSV to analyze your own data.")
    raw_inventory = read_inventory(sample_path)
else:
    raw_inventory = read_inventory(uploaded_file)

if raw_inventory is not None:
    st.subheader("CSV preview")
    st.dataframe(raw_inventory.head(10), use_container_width=True)
    inventory, invalid_rows = prepare_inventory(raw_inventory)

    if invalid_rows is not None and not invalid_rows.empty:
        with st.expander(f"View {invalid_rows.shape[0]} excluded invalid row(s)"):
            st.dataframe(invalid_rows, use_container_width=True)

    if inventory is not None:
        flagged = get_reorder_rows(inventory)
        if flagged.empty:
            st.success("No items are projected to run out before their lead time.")
        else:
            st.subheader("Reorder priorities")
            critical_count = flagged["urgency"].eq("Critical").sum()
            supplier_count = flagged["supplier"].nunique()
            unit_total = flagged["reorder_quantity"].sum()
            metric_columns = st.columns(3)
            metric_columns[0].metric("Items to reorder", int(flagged["sku"].count()))
            metric_columns[1].metric("Suppliers", int(supplier_count))
            metric_columns[2].metric("Units to reorder", int(unit_total))
            st.caption(f"Critical items (at most one day of stock): {int(critical_count)}")

            visible_rows = flagged[DISPLAY_COLUMNS].copy()
            visible_rows["days_of_stock_left"] = visible_rows[
                "days_of_stock_left"
            ].map(lambda days: round(days, 2) if pd.notna(days) else "No sales")
            st.dataframe(
                visible_rows.style.apply(style_urgency, axis=1),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download reorder list as CSV",
                data=flagged[DISPLAY_COLUMNS].to_csv(index=False).encode("utf-8"),
                file_name="inventory_reorder_list.csv",
                mime="text/csv",
            )

            st.subheader("AI priority summary and supplier email drafts")
            st.warning(
                "AI-generated text is a draft. Verify item details and approve it before sending."
            )
            if st.button("Generate AI summary and supplier drafts", type="primary"):
                api_key = get_api_key()
                if not api_key:
                    st.error(
                        "GROQ_API_KEY is not configured. Add it to the app's Streamlit secrets "
                        "or a local .env file."
                    )
                else:
                    client = Groq(api_key=api_key)
                    with st.spinner("Generating the priority summary..."):
                        try:
                            summary = make_priority_summary(client, flagged)
                        except (APIError, json.JSONDecodeError, ValueError) as error:
                            st.error(f"Could not generate the priority summary: {error}")
                        else:
                            st.markdown("**Priority summary**")
                            st.write(summary)

                    st.markdown("**Supplier email drafts (JSON)**")
                    for supplier, supplier_rows in flagged.groupby("supplier", sort=True):
                        try:
                            email = make_supplier_email(client, supplier, supplier_rows)
                        except (APIError, json.JSONDecodeError, ValueError) as error:
                            st.error(f"Could not draft an email for {supplier}: {error}")
                        else:
                            st.caption(f"Review before sending to {supplier}.")
                            st.json(email)
