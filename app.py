import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Load Dataset
# -----------------------------
dataset = pd.read_csv(r"C:\Users\Admin\Desktop\Banck\bank.csv")

# Encode categorical columns
encoders = {}
for col in dataset.columns:
    if dataset[col].dtype == 'object':
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col])
        encoders[col] = le

# Features & Target
X = dataset.drop('deposit', axis=1)
y = dataset['deposit']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("💳 Bank Deposit Prediction App")
st.write("This AI app predicts whether a customer will **subscribe to a bank deposit**.")

# User Input Form (Main Page, not Sidebar)
st.header("📋 Enter Customer Details")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        job = st.selectbox("Job", encoders['job'].classes_)
        marital = st.selectbox("Marital Status", encoders['marital'].classes_)
        education = st.selectbox("Education", encoders['education'].classes_)
        default = st.selectbox("Default", encoders['default'].classes_)
        balance = st.number_input("Balance", -5000, 50000, 1000)
        housing = st.selectbox("Housing Loan", encoders['housing'].classes_)
        loan = st.selectbox("Personal Loan", encoders['loan'].classes_)

    with col2:
        contact = st.selectbox("Contact", encoders['contact'].classes_)
        day = st.number_input("Day of Month", 1, 31, 5)
        month = st.selectbox("Month", encoders['month'].classes_)
        duration = st.number_input("Call Duration (sec)", 1, 5000, 200)
        campaign = st.number_input("Campaign Contacts", 1, 50, 1)
        pdays = st.number_input("Previous Days (-1 = none)", -1, 999, -1)
        previous = st.number_input("Previous Campaign Contacts", 0, 100, 0)
        poutcome = st.selectbox("Previous Outcome", encoders['poutcome'].classes_)

    submitted = st.form_submit_button("🔮 Predict")

# -----------------------------
# Prediction Logic
# -----------------------------
if submitted:
    # Convert input into dataframe
    data = {
        'age': [age],
        'job': [encoders['job'].transform([job])[0]],
        'marital': [encoders['marital'].transform([marital])[0]],
        'education': [encoders['education'].transform([education])[0]],
        'default': [encoders['default'].transform([default])[0]],
        'balance': [balance],
        'housing': [encoders['housing'].transform([housing])[0]],
        'loan': [encoders['loan'].transform([loan])[0]],
        'contact': [encoders['contact'].transform([contact])[0]],
        'day': [day],
        'month': [encoders['month'].transform([month])[0]],
        'duration': [duration],
        'campaign': [campaign],
        'pdays': [pdays],
        'previous': [previous],
        'poutcome': [encoders['poutcome'].transform([poutcome])[0]]
    }
    input_df = pd.DataFrame(data)
    input_scaled = scaler.transform(input_df)

    # Predictions
    log_pred = log_reg.predict(input_scaled)[0]
    rf_pred = rf_model.predict(input_scaled)[0]

    log_prob = log_reg.predict_proba(input_scaled)[0][1] * 100
    rf_prob = rf_model.predict_proba(input_scaled)[0][1] * 100

    # Show Results
    st.subheader("🔮 Predictions")
    st.write(f"**Logistic Regression:** {'✅ Deposit' if log_pred==1 else '❌ No Deposit'} "
             f"(Confidence: {log_prob:.2f}%)")
    st.write(f"**Random Forest:** {'✅ Deposit' if rf_pred==1 else '❌ No Deposit'} "
             f"(Confidence: {rf_prob:.2f}%)")

# -----------------------------
# Model Performance
# -----------------------------
st.header("📊 Model Performance (on Test Data)")

log_acc = accuracy_score(y_test, log_reg.predict(X_test))
rf_acc = accuracy_score(y_test, rf_model.predict(X_test))

st.write(f"**Logistic Regression Accuracy:** {log_acc:.2%}")
st.write(f"**Random Forest Accuracy:** {rf_acc:.2%}")

# Confusion Matrix
cm = confusion_matrix(y_test, rf_model.predict(X_test))
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_title("Confusion Matrix - Random Forest")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.text("Classification Report (Random Forest):")
st.text(classification_report(y_test, rf_model.predict(X_test)))




#python -m streamlit run app.py
#cd C:\Users\Admin\Desktop\mm
