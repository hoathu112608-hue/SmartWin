import streamlit as st
import pandas as pd
import os
import io
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

# 1. Page Configuration
st.set_page_config(page_title="SmartWin Predictor", layout="wide")
st.title("🏆 SmartWin Predictor")
st.markdown("Evaluating project win probability using historical data (2023-2025).")

# 2. Data Loading & Cleaning
@st.cache_data
def load_data():
    files = [
        '2312SalesReport(DistyDCincluded_TTLresidualcumulative).xlsx',
        '2412SalesReport(DistyDCincluded_TTLresidualcumulative).xlsx',
        '2512SalesReport(DistyDCincluded_TTLresidualcumulative).xlsx'
    ]
    df_list = []
    for f in files:
        if os.path.exists(f):
            df_temp = pd.read_excel(f)
            df_list.append(df_temp)
    
    if not df_list:
        st.error("Missing historical Excel files! Please check your folder.")
        st.stop()
        
    full_df = pd.concat(df_list, ignore_index=True).fillna('Unknown')
    
    # Clean numeric columns to prevent errors
    numeric_cols = ['DI_AMT', 'Chance_AMT']
    for col in numeric_cols:
        if col in full_df.columns:
            full_df[col] = pd.to_numeric(full_df[col], errors='coerce').fillna(0)
    
    # Target Variable: Based on "Design Win" stage
    full_df['Is_Success'] = (full_df['Stage'] == 'Design Win').astype(int)
    return full_df

df = load_data()

# 3. Model Training
features = ['Customer Name', 'Application', 'Product Line', 'Region', 'Chance_AMT', 'DI_AMT']
X = df[features].copy()
y = df['Is_Success']

# Categorical Encoders
encoders = {col: LabelEncoder().fit(list(X[col].astype(str).unique()) + ['Unknown']) 
            for col in ['Customer Name', 'Application', 'Product Line', 'Region']}

# Encode training data
X_encoded = X.copy()
for col in encoders:
    X_encoded[col] = encoders[col].transform(X[col].astype(str))

# Machine Learning Engine
model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_encoded, y)

# 4. Visualization Dashboard
st.subheader("📊 Historical Data Insights")
col1, col2 = st.columns(2)
with col1:
    st.write("**Win Rate by Region (%)**")
    st.bar_chart(df.groupby('Region')['Is_Success'].mean() * 100)

with col2:
    st.write("**Success Count by Product Line**")
    st.bar_chart(df[df['Is_Success'] == 1].groupby('Product Line').size())

# 5. Prediction Sidebar (User Input)
st.sidebar.header("📝 New Project Details")
input_customer = st.sidebar.text_input("Customer Name")
input_app = st.sidebar.selectbox("Application", options=sorted(df['Application'].unique()))
input_prod = st.sidebar.selectbox("Product Line", options=sorted(df['Product Line'].unique()))
input_reg = st.sidebar.selectbox("Region", options=sorted(df['Region'].unique()))
input_chance_amt = st.sidebar.number_input("Chance_AMT", value=0.0)
input_di_amt = st.sidebar.number_input("DI_AMT", value=0.0)

# 6. Prediction Logic & Professional Reporting
if st.sidebar.button("Analyze Probability"):
    # Create display data for the report (Readable text)
    display_data = pd.DataFrame([[
        input_customer if input_customer else "Unknown", 
        input_app, 
        input_prod, 
        input_reg, 
        input_chance_amt, 
        input_di_amt
    ]], columns=features)
    
    # Create encoded data for AI
    input_data_encoded = display_data.copy()
    for col in encoders:
        input_data_encoded[col] = encoders[col].transform(
            [val if val in encoders[col].classes_ else 'Unknown' for val in display_data[col].astype(str)]
        )

    # Calculate Probability
    prob = model.predict_proba(input_data_encoded)[0][1]
    prob_percent = f"{prob*100:.1f}%"
    
    # UI Display
    st.markdown("---")
    st.header(f"📈 Predicted Success Rate: {prob_percent}")
    st.progress(prob)
    st.write(f"💡 Historical Baseline: **{(df['Is_Success'].mean()*100):.1f}%**")
    
    # Determine Strategy
    if prob < 0.3:
        strategy = "Low potential. Consider increasing scope (Chance_AMT) or selecting a different region."
        st.error(f"**Strategy Suggestion:** {strategy}")
    else:
        strategy = "Promising project! Focus on accelerating the sales cycle."
        st.success(f"**Strategy Suggestion:** {strategy}")
        
    # Prepare Data for Excel
    display_data['Predicted Success Rate'] = prob_percent
    display_data['Strategy Suggestion'] = strategy
    display_data['Analysis Date'] = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    # Create Formatted Excel File
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        display_data.to_excel(writer, index=False, sheet_name='Sales_AI_Report')
        
        workbook = writer.book
        worksheet = writer.sheets['Sales_AI_Report']
        
        # Professional Formatting
        header_fmt = workbook.add_format({'bold': True, 'bg_color': '#1F4E78', 'font_color': 'white', 'border': 1})
        cell_fmt = workbook.add_format({'border': 1, 'text_wrap': True, 'align': 'vcenter'})
        
        # Apply formatting to columns
        for col_num, value in enumerate(display_data.columns.values):
            worksheet.write(0, col_num, value, header_fmt)
            worksheet.set_column(col_num, col_num, 25) # Set column width
        
        # Highlight Strategy Column
        worksheet.set_column(7, 7, 60, cell_fmt) 

    st.download_button(
        label="📥 Download Professional Report", 
        data=output.getvalue(), 
        file_name=f"SmartWin_Report_{input_customer if input_customer else 'NewProject'}.xlsx", 
        mime="application/vnd.ms-excel"
    )