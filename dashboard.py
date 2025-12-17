import streamlit as st
import pandas as pd
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Retail Mining Dashboard", layout="wide")
st.title("🛒 AI Retail Analytics Dashboard")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    try:
        # Load CSVs
        df_clean = pd.read_csv('cleaned_sales_data.csv')
        df_kmeans = pd.read_csv('customer_segmentation_results.csv')
        df_anom = pd.read_csv('dbscan_anomalies.csv')
        df_rules = pd.read_csv('association_rules_rooted.csv')

        # 1. DATA PREP: Convert dates
        if 'InvoiceDate' in df_clean.columns:
            df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
        
        # 2. DATA PREP: Fix Cluster Column Name
        # Check for various possible names
        if 'Cluster' in df_kmeans.columns:
            df_kmeans.rename(columns={'Cluster': 'Cluster_KMeans'}, inplace=True)

        # 3. DATA PREP: Fix Apriori Column Names (The Error Fix)
        # mlxtend outputs lowercase names, we need consistent names
        rename_map = {
            'antecedents': 'Item A',
            'consequents': 'Item B',
            'lift': 'Lift',
            'confidence': 'Confidence',
            'support': 'Support'
        }
        # Only rename columns that actually exist
        df_rules.rename(columns={k: v for k, v in rename_map.items() if k in df_rules.columns}, inplace=True)

        # 4. Clean "frozenset" formatting if present
        if 'Item A' in df_rules.columns:
            def clean_rule(val):
                return str(val).replace("frozenset({'", "").replace("'})", "").replace("'", "")
            
            df_rules['Item A'] = df_rules['Item A'].apply(clean_rule)
            df_rules['Item B'] = df_rules['Item B'].apply(clean_rule)
            
        return df_clean, df_kmeans, df_anom, df_rules
        
    except FileNotFoundError as e:
        st.error(f"❌ Missing File: {e}")
        return None, None, None, None

df_clean, df_kmeans, df_anom, df_rules = load_data()

# Stop app if data failed to load
if df_clean is None:
    st.stop()

# --- SIDEBAR NAVIGATION ---
page = st.sidebar.radio("Navigate", ["Overview", "Customer Segments", "Anomaly Detection", "Product Recommender"])

# --- TAB 1: OVERVIEW ---
if page == "Overview":
    st.header("📈 Business Performance")
    
    # Metrics
    total_sales = df_clean['TotalSales'].sum() if 'TotalSales' in df_clean.columns else 0
    st.metric("Total Revenue", f"${total_sales:,.0f}")

    # Sales Trend
    if 'InvoiceDate' in df_clean.columns:
        st.subheader("Revenue Trend")
        df_clean['Month'] = df_clean['InvoiceDate'].dt.to_period('M').astype(str)
        monthly_sales = df_clean.groupby('Month')['TotalSales'].sum().reset_index()
        fig = px.line(monthly_sales, x='Month', y='TotalSales', markers=True)
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 2: SEGMENTS ---
# --- TAB 2: SEGMENTS (WebGL-Safe Version) ---
elif page == "Customer Segments":
    st.header("👥 Customer Segmentation (K-Means)")
    
    # Check if the cluster column exists
    if 'Cluster_KMeans' in df_kmeans.columns:
        
        # --- 2D BUBBLE CHART (Works everywhere) ---
        # X-axis: Recency (How recently they bought)
        # Y-axis: Frequency (How often they buy)
        # Bubble Size: Monetary (How much they spend)
        # Color: Cluster Group
        
        fig_2d = px.scatter(
            df_kmeans, 
            x='Recency', 
            y='Frequency', 
            size='Monetary', 
            color='Cluster_KMeans',
            hover_name='Cluster_KMeans',
            title="Customer Clusters (2D Bubble Chart)",
            # Force standard drawing mode (SVG) to avoid WebGL errors
            render_mode='svg',
            size_max=60, 
            opacity=0.6,
            height=600
        )
        
        # Update layout to look nice
        fig_2d.update_layout(
            xaxis_title="Recency (Days)",
            yaxis_title="Frequency (Transactions)",
            legend_title="Cluster"
        )
        
        st.plotly_chart(fig_2d, use_container_width=True)
        
        st.info("💡 **How to read this:** Larger bubbles mean higher spending. We use a 2D chart here to ensure compatibility with all browsers.")

        # Cluster Stats Table
        st.subheader("Cluster Profiles")
        summary = df_kmeans.groupby('Cluster_KMeans')[['Recency', 'Frequency', 'Monetary']].mean()
        st.dataframe(summary.style.highlight_max(axis=0))
        
    else:
        st.error("Cluster column not found. Please run the K-Means fix script in Jupyter.")
# --- TAB 3: ANOMALIES ---
elif page == "Anomaly Detection":
    st.header("🚨 Anomaly Detection (DBSCAN)")
    st.metric("Anomalies Detected", len(df_anom))
    
    st.subheader("High-Value Anomalies (Review Needed)")
    st.dataframe(df_anom.sort_values(by='Monetary', ascending=False).head(10))

# --- TAB 4: RECOMMENDER ---
elif page == "Product Recommender":
    st.header("🧺 Product Recommendations (Apriori)")
    
    # Check if Item A exists (Safety Check)
    if 'Item A' in df_rules.columns and 'Lift' in df_rules.columns:
        # User selects a product
        items = sorted(df_rules['Item A'].unique())
        selected_item = st.selectbox("Select a Product:", items)
        
        # Filter rules
        recs = df_rules[df_rules['Item A'] == selected_item].sort_values(by='Lift', ascending=False)
        
        if not recs.empty:
            st.success(f"If they buy **{selected_item}**, recommend:")
            st.table(recs[['Item B', 'Lift', 'Confidence']].head(5))
        else:
            st.info("No strong associations found.")
    else:
        st.error(f"Rule columns not found. Columns present: {list(df_rules.columns)}")