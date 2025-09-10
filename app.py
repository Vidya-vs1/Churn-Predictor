import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("Churn Prediction Dashboard")
menu = st.sidebar.radio("Select Option:", ["Upload Data", "EDA", "Train Model", "Predict"])

# -------------------------------
# Upload Data
# -------------------------------
if "df" not in st.session_state:
    st.session_state.df = None

if menu == "Upload Data":
    st.header("📂 Upload Your Dataset")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success("✅ Data uploaded successfully!")
        st.write("Preview of dataset:", df.head())

# -------------------------------
# Exploratory Data Analysis
# -------------------------------
elif menu == "EDA":
    if st.session_state.df is not None:
        df = st.session_state.df
        st.header("📊 Exploratory Data Analysis")

        st.write("### Dataset Overview")
        st.write(df.head())
        st.write("Shape:", df.shape)
        st.write("Columns:", df.columns.tolist())

        st.write("### Missing Values")
        st.write(df.isnull().sum())

        st.write("### Churn Distribution")
        if "Churn" in df.columns:
            fig, ax = plt.subplots()
            sns.countplot(x="Churn", data=df, ax=ax)
            st.pyplot(fig)
        else:
            st.warning("⚠️ Column `Churn` not found in dataset")
    else:
        st.warning("⚠️ Please upload data first in 'Upload Data' tab.")

# -------------------------------
# Train Model
# -------------------------------
elif menu == "Train Model":
    if st.session_state.df is not None:
        df = st.session_state.df
        st.header("🤖 Train Logistic Regression Model")

        if "Churn" not in df.columns:
            st.error("Dataset must contain a `Churn` column as target variable")
        else:
            X = df.drop("Churn", axis=1)
            y = df["Churn"]

            # Convert categorical to numeric
            X = pd.get_dummies(X, drop_first=True)

            # Train/test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)

            # Predictions
            y_pred = model.predict(X_test)

            st.subheader("📈 Model Performance")
            st.write("Accuracy:", accuracy_score(y_test, y_pred))
            st.text("Classification Report:")
            st.text(classification_report(y_test, y_pred))

            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            st.pyplot(fig)

            # Save model to session
            st.session_state.model = model
            st.session_state.features = X.columns
            st.success("✅ Model trained successfully!")
    else:
        st.warning("⚠️ Please upload data first.")

# -------------------------------
# Predict
# -------------------------------
elif menu == "Predict":
    if "model" in st.session_state and "features" in st.session_state:
        st.header("🔮 Make Prediction")
        model = st.session_state.model
        features = st.session_state.features

        st.subheader("Enter Customer Details")

        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
        monthly_charges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
        total_charges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=800.0)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

        # Create dataframe with selected features
        input_data = pd.DataFrame({
            "tenure": [tenure],
            "MonthlyCharges": [monthly_charges],
            "TotalCharges": [total_charges],
            "Contract": [contract],
            "InternetService": [internet],
            "PaymentMethod": [payment]
        })

        # Encode categorical features same way as training
        input_data = pd.get_dummies(input_data, drop_first=True)
        for col in features:
            if col not in input_data:
                input_data[col] = 0
        input_data = input_data[features]  # ensure same column order

        # Predict
        # Predict
        if st.button("🔮 Predict Churn"):
            prediction = model.predict(input_data)[0]
            st.subheader("✅ Prediction Result")
            st.write("Churn" if prediction == 1 else "Not Churn")

    else:
        st.warning("⚠️ Please train a model first.")
