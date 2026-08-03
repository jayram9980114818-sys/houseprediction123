import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="Movie Rating Predictor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI (FIXED: unsafe_allow_html=True)
st.markdown("""
<style>
    .metric-card {
        background-color: #1E222D;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #2E3440;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: bold;
        color: #E50914;
    }
    .metric-label {
        font-size: 14px;
        color: #A0AAB0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #1E222D 0%, #2A2E3D 100%);
        border-left: 5px solid #E50914;
        padding: 20px;
        border-radius: 8px;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================
st.title("🎬 Movie Rating Predictor & Recommendation System")
st.caption("Predict ratings and analyze real-life variance ranges using Multiple Linear Regression")

st.divider()

# ==========================================
# 1. DATASET LOADING (Excel / CSV Uploader)
# ==========================================
st.sidebar.header("📁 Dataset Configuration")
uploaded_file = st.sidebar.file_uploader("Upload your Excel or CSV File", type=["xlsx", "xls", "csv"])

@st.cache_data
def generate_sample_dataset():
    np.random.seed(42)
    n = 500
    budget = np.random.uniform(5, 250, n)
    runtime = np.random.uniform(80, 180, n)
    action = np.random.choice([0, 1], n, p=[0.6, 0.4])
    drama = np.random.choice([0, 1], n, p=[0.5, 0.5])
    cast = np.random.uniform(1, 10, n)
    
    rating = (
        1.5 + 0.005 * budget + 0.008 * runtime + 0.25 * drama 
        - 0.15 * action + 0.22 * cast + np.random.normal(0, 0.4, n)
    )
    rating = np.clip(rating, 1.0, 5.0)

    return pd.DataFrame({
        'Budget_Millions': budget,
        'Runtime_Mins': runtime,
        'Genre_Action': action,
        'Genre_Drama': drama,
        'Cast_Popularity': cast,
        'Movie_Rating': rating
    })

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.sidebar.success("Excel dataset uploaded successfully!")
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
        df = generate_sample_dataset()
else:
    st.sidebar.info("Using sample dataset. Upload your Excel file above.")
    df = generate_sample_dataset()

st.sidebar.subheader("Dataset Preview")
st.sidebar.dataframe(df.head(10), hide_index=True)

# ==========================================
# 2. MODEL TRAINING & NORMALIZATION
# ==========================================
feature_cols = ['Budget_Millions', 'Runtime_Mins', 'Genre_Action', 'Genre_Drama', 'Cast_Popularity']
target_col = 'Movie_Rating'

# Check if required columns exist in dataset
missing_cols = [col for col in feature_cols + [target_col] if col not in df.columns]

if missing_cols:
    st.error(f"⚠️ Missing columns in dataset: `{missing_cols}`. Please update column names or use sample dataset.")
    st.stop()

X = df[feature_cols]
y = df[target_col]

test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100.0
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

# Normalization using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Multiple Linear Regression Model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_test_pred = model.predict(X_test_scaled)

# Metrics calculation
n_test = X_test.shape[0]
p = X_test.shape[1]
r2_test = r2_score(y_test, y_test_pred)
adj_r2_test = 1 - (1 - r2_test) * (n_test - 1) / (n_test - p - 1)
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
residual_std = np.std(y_test - y_test_pred)

# ==========================================
# 3. PERFORMANCE DASHBOARD
# ==========================================
st.subheader("📊 Model Performance & Adjusted R²")
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{adj_r2_test:.3f}</div><div class="metric-label">Adjusted R² Score</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{r2_test:.3f}</div><div class="metric-label">R² Score</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{rmse:.3f}</div><div class="metric-label">RMSE (Test Error)</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{n_test}</div><div class="metric-label">Test Samples</div></div>', unsafe_allow_html=True)

st.write("")

# Visualizations
tab1, tab2 = st.tabs(["📉 Actual vs Predicted Chart", "📌 Feature Importance"])

with tab1:
    fig_pred = px.scatter(
        x=y_test, 
        y=y_test_pred, 
        labels={'x': 'Actual Rating', 'y': 'Predicted Rating'},
        title="Actual vs Predicted Movie Ratings",
        trendline="ols",
        template="plotly_dark",
        color_discrete_sequence=['#E50914']
    )
    st.plotly_chart(fig_pred, use_container_width=True)

with tab2:
    coef_df = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)
    
    fig_coef = px.bar(
        coef_df, 
        x='Coefficient', 
        y='Feature', 
        orientation='h',
        title="Impact of Each Feature on Movie Rating",
        template="plotly_dark",
        color='Coefficient',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig_coef, use_container_width=True)

st.divider()

# ==========================================
# 4. INTERACTIVE INPUT & CRASH-PROOF PREDICTION
# ==========================================
st.subheader("🎯 Predict Rating & Expected Real-Life Range")

with st.form("prediction_form"):
    st.markdown("Enter proposed movie metadata:")
    c1, c2, c3 = st.columns(3)
    
    with c1:
        budget_input = st.number_input("Budget ($ Millions)", min_value=0.1, max_value=500.0, value=50.0, step=1.0)
        runtime_input = st.number_input("Runtime (Minutes)", min_value=30.0, max_value=300.0, value=110.0, step=1.0)
    with c2:
        cast_input = st.slider("Cast Popularity (1 to 10)", min_value=1.0, max_value=10.0, value=7.5, step=0.1)
        genre_drama_input = st.selectbox("Drama Genre?", options=["No", "Yes"])
    with c3:
        genre_action_input = st.selectbox("Action Genre?", options=["No", "Yes"])
        confidence_level = st.select_slider("Confidence Level (%)", options=[80, 90, 95, 99], value=95)

    submit_button = st.form_submit_button("⚡ Predict Rating")

if submit_button:
    try:
        # Crash-Proof Input Validation
        if budget_input <= 0 or runtime_input <= 0:
            st.error("⚠️ Invalid Entry: Budget and Runtime must be greater than 0.")
        else:
            is_action = 1 if genre_action_input == "Yes" else 0
            is_drama = 1 if genre_drama_input == "Yes" else 0
            
            # Feature dataframe to prevent scikit-learn feature name warnings
            input_df = pd.DataFrame([[budget_input, runtime_input, is_action, is_drama, cast_input]], columns=feature_cols)
            scaled_input = scaler.transform(input_df)
            
            # Prediction
            predicted_rating = model.predict(scaled_input)[0]
            predicted_rating_clipped = float(np.clip(predicted_rating, 1.0, 5.0))
            
            # Confidence Interval Calculation
            z_scores = {80: 1.28, 90: 1.645, 95: 1.96, 99: 2.576}
            margin_of_error = z_scores[confidence_level] * residual_std
            
            lower_bound = np.clip(predicted_rating_clipped - margin_of_error, 1.0, 5.0)
            upper_bound = np.clip(predicted_rating_clipped + margin_of_error, 1.0, 5.0)
            
            # Output
            st.markdown(f"""
            <div class="prediction-box">
                <h3>Predicted Movie Rating: <span style="color: #E50914;">{predicted_rating_clipped:.2f} / 5.0 ⭐</span></h3>
                <p><b>Expected Real-Life Variation Range ({confidence_level}% Confidence):</b></p>
                <p>In real-life scenarios, the rating is expected to fall between <b>{lower_bound:.2f}⭐</b> and <b>{upper_bound:.2f}⭐</b> (Variance: ±{margin_of_error:.2f}).</p>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"🚨 Invalid Data / Processing Error: {e}")