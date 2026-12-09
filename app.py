
import sqlite3
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# APP CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Finance AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_FILE = Path(__file__).with_name("finance.db")
MODEL_FILE = Path(__file__).with_name("expense_model.pkl")

EXPENSE_CATEGORIES = [
    "Food",
    "Transport",
    "Education",
    "Healthcare",
    "Utilities",
    "Housing",
    "Shopping",
    "Entertainment",
    "Other",
]

INCOME_CATEGORIES = [
    "Salary",
    "Business",
    "Other",
]


# ---------------------------------------------------------
# DATABASE FUNCTIONS
# ---------------------------------------------------------
def connect_db():
    return sqlite3.connect(DB_FILE)


def create_table():
    with connect_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_date TEXT NOT NULL,
                description TEXT NOT NULL,
                category TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL
            )
            """
        )
        conn.commit()


def add_transaction(
    transaction_date,
    description,
    category,
    transaction_type,
    amount,
):
    with connect_db() as conn:
        conn.execute(
            """
            INSERT INTO transactions
            (transaction_date, description, category,
             transaction_type, amount)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                transaction_date,
                description.strip(),
                category,
                transaction_type,
                float(amount),
            ),
        )
        conn.commit()


def get_transactions():
    with connect_db() as conn:
        return pd.read_sql_query(
            """
            SELECT id, transaction_date, description, category,
                   transaction_type, amount
            FROM transactions
            ORDER BY transaction_date DESC, id DESC
            """,
            conn,
        )


def delete_transaction(transaction_id):
    with connect_db() as conn:
        conn.execute(
            "DELETE FROM transactions WHERE id = ?",
            (int(transaction_id),),
        )
        conn.commit()


create_table()


# ---------------------------------------------------------
# LOAD THE TRAINED AI MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    if MODEL_FILE.exists():
        try:
            return joblib.load(MODEL_FILE)
        except Exception:
            return None

    return None


model = load_model()


# ---------------------------------------------------------
# AI CATEGORY PREDICTION
# ---------------------------------------------------------
def predict_category(description, transaction_type):
    """
    Predict a category from the description.
    Only categories valid for the selected transaction type
    are considered.
    """

    if model is None or not description.strip():
        return None

    try:
        probabilities = model.predict_proba([description])[0]
        model_classes = list(model.classes_)

        if transaction_type == "Income":
            allowed_categories = INCOME_CATEGORIES
        else:
            allowed_categories = EXPENSE_CATEGORIES

        candidates = [
            (category, float(probability))
            for category, probability in zip(
                model_classes,
                probabilities,
            )
            if category in allowed_categories
        ]

        if not candidates:
            return None

        predicted_category = max(
            candidates,
            key=lambda item: item[1],
        )[0]

        return predicted_category

    except Exception:
        return None


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if st.session_state.pop("reset_transaction_form", False):
    st.session_state["transaction_date"] = date.today()
    st.session_state["transaction_description"] = ""
    st.session_state["transaction_type"] = "Expense"
    st.session_state["transaction_amount"] = 0.0
    st.session_state["selected_category"] = "Other"
    st.session_state["last_prediction_key"] = None

if "transaction_date" not in st.session_state:
    st.session_state["transaction_date"] = date.today()

if "transaction_description" not in st.session_state:
    st.session_state["transaction_description"] = ""

if "transaction_type" not in st.session_state:
    st.session_state["transaction_type"] = "Expense"

if "transaction_amount" not in st.session_state:
    st.session_state["transaction_amount"] = 0.0

if "selected_category" not in st.session_state:
    st.session_state["selected_category"] = "Other"

if "last_prediction_key" not in st.session_state:
    st.session_state["last_prediction_key"] = None


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.sidebar.title("💰 Finance AI")
st.sidebar.caption("Personal Finance Management System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Add Transaction",
        "Transaction History",
    ],
)

st.sidebar.divider()
st.sidebar.info("AI-powered financial tracking and analysis.")
st.sidebar.caption("Personal Finance Management System")


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":

    st.title("📊 Financial Dashboard")
    st.caption(
        "Overview of your income, expenses, and spending."
    )

    df = get_transactions()

    if df.empty:
        st.info(
            "No transactions yet. Add your first transaction "
            "to see your dashboard."
        )

    else:
        df["amount"] = pd.to_numeric(
            df["amount"],
            errors="coerce",
        ).fillna(0)

        income = df.loc[
            df["transaction_type"] == "Income",
            "amount",
        ].sum()

        expenses = df.loc[
            df["transaction_type"] == "Expense",
            "amount",
        ].sum()

        balance = income - expenses

        savings_rate = (
            balance / income * 100
            if income > 0
            else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Income",
            f"{income:,.2f} ETB",
        )

        col2.metric(
            "Total Expenses",
            f"{expenses:,.2f} ETB",
        )

        col3.metric(
            "Remaining Balance",
            f"{balance:,.2f} ETB",
        )

        col4.metric(
            "Savings Rate",
            f"{savings_rate:.1f}%",
        )

        st.divider()

        expense_df = df[
            df["transaction_type"] == "Expense"
        ].copy()

        income_df = df[
            df["transaction_type"] == "Income"
        ].copy()

        left, right = st.columns(2)

        with left:
            st.subheader("Expenses by Category")

            if not expense_df.empty:
                category_totals = (
                    expense_df.groupby(
                        "category",
                        as_index=False,
                    )["amount"]
                    .sum()
                    .sort_values(
                        "amount",
                        ascending=False,
                    )
                )

                fig = px.pie(
                    category_totals,
                    names="category",
                    values="amount",
                    hole=0.4,
                    title="Expense Distribution",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )
            else:
                st.info(
                    "No expense transactions to display."
                )

        with right:
            st.subheader("Income and Expenses")

            summary = pd.DataFrame(
                {
                    "Type": ["Income", "Expenses"],
                    "Amount": [income, expenses],
                }
            )

            fig = px.bar(
                summary,
                x="Type",
                y="Amount",
                color="Type",
                title="Income vs Expenses",
                text_auto=".2f",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        st.subheader("Recent Transactions")

        recent = df.head(10).copy()

        recent["amount"] = recent["amount"].map(
            lambda value: f"{value:,.2f} ETB"
        )

        st.dataframe(
            recent[
                [
                    "transaction_date",
                    "description",
                    "category",
                    "transaction_type",
                    "amount",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        if not income_df.empty:
            st.subheader("Income by Category")

            income_totals = (
                income_df.groupby(
                    "category",
                    as_index=False,
                )["amount"]
                .sum()
                .sort_values(
                    "amount",
                    ascending=False,
                )
            )

            st.dataframe(
                income_totals,
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------
# ADD TRANSACTION
# ---------------------------------------------------------
elif page == "Add Transaction":

    st.title("➕ Add New Transaction")

    st.caption(
        "Enter your transaction details. "
        "The AI automatically selects a category from your description."
    )

    saved_message = st.session_state.pop(
        "transaction_saved_message",
        None,
    )

    if saved_message:
        st.success(saved_message)

    transaction_type = st.selectbox(
        "Transaction Type",
        ["Expense", "Income"],
        key="transaction_type",
    )

    transaction_date = st.date_input(
        "Transaction Date",
        key="transaction_date",
    )

    description = st.text_input(
        "Description",
        key="transaction_description",
        placeholder="Example: Bought food at the market",
        help="Write what you received or what you spent money on.",
    )

    # Choose categories according to transaction type.
    if transaction_type == "Income":
        available_categories = INCOME_CATEGORIES
    else:
        available_categories = EXPENSE_CATEGORIES

    # Predict the category automatically.
    prediction_key = (
        description.strip(),
        transaction_type,
    )

    # Predict again only when the description or type changes.
    if st.session_state["last_prediction_key"] != prediction_key:

        predicted_category = predict_category(
            description,
            transaction_type,
        )

        if predicted_category in available_categories:
            st.session_state["selected_category"] = (
                predicted_category
            )
        else:
            st.session_state["selected_category"] = "Other"

        st.session_state["last_prediction_key"] = prediction_key

    # Make sure the selected category is valid.
    if (
        st.session_state["selected_category"]
        not in available_categories
    ):
        st.session_state["selected_category"] = "Other"

    # The AI prediction is automatically selected here.
    # The user can still change it manually.
    category = st.selectbox(
        "Category",
        available_categories,
        key="selected_category",
    )

    amount = st.number_input(
        "Amount (ETB)",
        min_value=0.0,
        step=10.0,
        format="%.2f",
        key="transaction_amount",
    )

    if st.button(
        "Save Transaction",
        type="primary",
        use_container_width=True,
    ):

        if not description.strip():
            st.error(
                "Please enter a transaction description."
            )

        elif amount <= 0:
            st.error(
                "Please enter an amount greater than zero."
            )

        else:
            try:
                add_transaction(
                    transaction_date.isoformat(),
                    description,
                    category,
                    transaction_type,
                    amount,
                )

                st.session_state[
                    "transaction_saved_message"
                ] = (
                    "Transaction saved successfully! "
                    f"Category: {category}"
                )

                st.session_state[
                    "reset_transaction_form"
                ] = True

                st.rerun()

            except Exception as error:
                st.error(
                    f"Could not save the transaction: {error}"
                )


# ---------------------------------------------------------
# TRANSACTION HISTORY
# ---------------------------------------------------------
elif page == "Transaction History":

    st.title("📜 Transaction History")

    st.caption(
        "View and delete your saved transactions."
    )

    df = get_transactions()

    if df.empty:
        st.info(
            "No transactions have been recorded yet."
        )

    else:
        display_df = df.copy()

        display_df["amount"] = display_df["amount"].map(
            lambda value: f"{value:,.2f} ETB"
        )

        st.dataframe(
            display_df[
                [
                    "id",
                    "transaction_date",
                    "description",
                    "category",
                    "transaction_type",
                    "amount",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        st.subheader("Delete a Transaction")

        transaction_ids = (
            df["id"].astype(int).tolist()
        )

        selected_id = st.selectbox(
            "Select Transaction ID",
            transaction_ids,
            format_func=lambda item: (
                f"ID {item} — "
                f"{df.loc[df['id'] == item, 'description'].iloc[0]}"
            ),
        )

        confirm_delete = st.checkbox(
            "I confirm that I want to delete this transaction."
        )

        if st.button(
            "Delete Selected Transaction",
            type="secondary",
        ):

            if not confirm_delete:
                st.warning(
                    "Please confirm before deleting."
                )

            else:
                delete_transaction(selected_id)

                st.success(
                    f"Transaction ID {selected_id} "
                    "deleted successfully."
                )

                st.rerun()
