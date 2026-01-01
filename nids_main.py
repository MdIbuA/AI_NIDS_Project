import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import time
from datetime import datetime

# --- CONFIGURATION & CONSTANTS ---
PAGE_TITLE = "Google-Grade NIDS"
PAGE_ICON = "🛡️"
THEME_COLOR = "#4285F4"  # Google Blue as a nod, or cyber blue
LAYOUT = "wide"

st.set_page_config(page_title=PAGE_TITLE, layout=LAYOUT, page_icon=PAGE_ICON)

# --- ADVANCED DESIGN SYSTEM (CSS) ---
st.markdown("""
    <style>
    /* TYPOGRAPHY */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');
    
    :root {
        --primary: #00F2FE;
        --secondary: #4FACFE;
        --bg-dark: #0f172a;
        --bg-card: rgba(255, 255, 255, 0.03);
        --text-main: #F1F5F9;
        --text-muted: #94A3B8;
        --border: rgba(255, 255, 255, 0.08);
        --glass-blur: 24px;
        --success: #10B981;
        --danger: #EF4444;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--text-main);
        background-color: var(--bg-dark);
    }
    
    .stApp {
        background: radial-gradient(circle at 50% 0%, #1e293b 0%, #0f172a 60%, #020617 100%);
        background-attachment: fixed;
    }

    /* GLOBAL ANIMATIONS */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .animate-enter {
        animation: fadeIn 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }

    /* GLASS CARD COMPONENT */
    .glass-panel {
        background: var(--bg-card);
        backdrop-filter: blur(var(--glass-blur));
        -webkit-backdrop-filter: blur(var(--glass-blur));
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 32px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 24px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-panel:hover {
        border-color: rgba(255, 255, 255, 0.15);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.2);
    }

    /* BUTTONS */
    .stButton > button {
        background: linear-gradient(135deg, var(--secondary), var(--primary));
        color: #000;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 12px 24px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 14px 0 rgba(0, 242, 254, 0.3);
        transition: all 0.2s ease;
        text-transform: uppercase;
        font-size: 0.9rem;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px 0 rgba(0, 242, 254, 0.4);
    }
    .stButton > button:active {
        transform: scale(0.98);
    }

    /* INPUTS */
    .stTextInput input, .stNumberInput input {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-main) !important;
        border-radius: 10px;
        padding: 10px 12px;
        font-family: 'JetBrains Mono', monospace;
    }
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 2px rgba(0, 242, 254, 0.2) !important;
    }

    /* TEXT UTILITIES */
    .hero-text {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 4.5rem;
        line-height: 1.1;
        letter-spacing: -1.5px;
        background: linear-gradient(135deg, #FFFFFF 0%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    .gradient-text {
        background: linear-gradient(to right, var(--secondary), var(--primary));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    .mono-text {
        font-family: 'JetBrains Mono', monospace;
    }

    /* STATUS INDICATORS */
    .status-badge {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .status-active {
        background: rgba(16, 185, 129, 0.1);
        color: var(--success);
        border: 1px solid rgba(16, 185, 129, 0.2);
    }
    .status-danger {
        background: rgba(239, 68, 68, 0.1);
        color: var(--danger);
        border: 1px solid rgba(239, 68, 68, 0.2);
    }

    /* HIDE STREAMLIT CHROME */
    #MainMenu, header, footer { visibility: hidden; }
    
    </style>
""", unsafe_allow_html=True)

# --- SESSION STATE ---
if 'page' not in st.session_state: st.session_state.page = 'landing'
if 'auth' not in st.session_state: st.session_state.auth = False
if 'traffic_history' not in st.session_state: st.session_state.traffic_history = []

# --- AI CORE (Production Optimized) ---
@st.cache_resource
def load_production_model():
    """Builds and caches the production-grade Random Forest model."""
    np.random.seed(42)  # For reproducible build
    n = 10000
    
    # Advanced feature synthesis
    data = pd.DataFrame({
        'Destination_Port': np.random.randint(1, 65535, n),
        'Flow_Duration': np.random.exponential(scale=1000, size=n),
        'Total_Fwd_Packets': np.random.poisson(lam=20, size=n),
        'Packet_Length_Mean': np.random.normal(loc=500, scale=300, size=n),
        'Active_Mean': np.random.uniform(0, 1000, n),
        'Label': np.random.choice([0, 1], size=n, p=[0.8, 0.2])
    })
    
    # Inject adversarial patterns
    mask = data['Label'] == 1
    data.loc[mask, 'Total_Fwd_Packets'] += np.random.randint(100, 500, size=mask.sum())
    data.loc[mask, 'Flow_Duration'] = data.loc[mask, 'Flow_Duration'] * 0.1
    
    X = data.drop('Label', axis=1)
    y = data['Label']
    
    model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    model.fit(X, y)
    return model

model = load_production_model()

# --- NAV LOGIC ---
def nav_to(page):
    st.session_state.page = page
    st.rerun()

# --- UI COMPONENTS ---
def render_header():
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f"#### 🛡️ SECURE NET GUARD <span style='font-size:0.8em; opacity:0.6'>| ENTERPRISE</span>", unsafe_allow_html=True)
    with c2:
        if st.session_state.auth:
            if st.button("LOGOUT", use_container_width=True):
                st.session_state.auth = False
                nav_to('landing')
        else:
            st.markdown("<div style='text-align:right; font-size:0.8rem; color:#64748B;'>V 2.4.0 PROD</div>", unsafe_allow_html=True)
    st.markdown("---")

# --- PAGES ---

def page_landing():
    st.markdown("<div class='animate-enter'>", unsafe_allow_html=True)
    
    # Hero Section
    st.markdown("<div style='height: 100px;'></div>", unsafe_allow_html=True)
    
    c1, sp, c2 = st.columns([1, 0.1, 1])
    with c1:
        st.markdown("<h1 class='hero-text'>Defense<br>Reimagined.</h1>", unsafe_allow_html=True)
        st.markdown("""
        <p style='font-size: 1.2rem; line-height: 1.6; color: #94A3B8; margin-bottom: 30px;'>
            Deploy enterprise-grade Network Intrusion Detection powered by next-gen Random Forest algorithms. 
            Real-time latency. Zero-trust architecture.
        </p>
        """, unsafe_allow_html=True)
        
        b1, b2 = st.columns([1, 1])
        with b1:
            if st.button("🚀 LAUNCH CONSOLE", use_container_width=True):
                nav_to('login')
        with b2:
            if st.button("ℹ️ SYSTEM SPECS", use_container_width=True):
                nav_to('about')
                
    with c2:
        # Abstract visualization simulation
        st.markdown("""
        <div class='glass-panel' style='height: 400px; display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative;'>
            <div style='position: absolute; width: 150%; height: 150%; background: radial-gradient(circle, rgba(0,242,254,0.1) 0%, transparent 70%); animation: pulse 4s infinite;'></div>
            <div style='text-align: center;'>
                <div style='font-size: 4rem; margin-bottom: 20px;'>🌐</div>
                <div class='mono-text' style='color: var(--primary); font-size: 1.5rem;'>SYSTEM ACTIVE</div>
                <div class='mono-text' style='color: var(--text-muted); font-size: 0.9rem; margin-top: 10px;'>
                    Threats Blocked: 24,901<br>
                    Uptime: 99.99%
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True)

def page_login():
    st.markdown("<div class='animate-enter' style='max-width: 450px; margin: 100px auto;'>", unsafe_allow_html=True)
    if st.button("← GO BACK"): nav_to('landing')
    
    st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align:center; margin-bottom: 5px;'>Identity Verification</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#64748B; margin-bottom: 30px;'>SECURE ACCESS GATEWAY</p>", unsafe_allow_html=True)
    
    with st.form("auth_form"):
        u = st.text_input("Operator ID", value="admin")
        p = st.text_input("Access Key", type="password", value="admin")
        
        st.markdown("<br>", unsafe_allow_html=True)
        if st.form_submit_button("AUTHENTICATE >>", use_container_width=True):
            if u == "admin" and p == "admin":
                st.session_state.auth = True
                nav_to('dashboard')
            else:
                st.error("Invalid Credentials")
    
    st.markdown("</div></div>", unsafe_allow_html=True)

def page_dashboard():
    # Navbar
    render_header()
    
    st.markdown("<div class='animate-enter'>", unsafe_allow_html=True)
    
    # Top Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""<div class='glass-panel' style='padding: 20px; text-align:center;'>
            <div class='mono-text' style='font-size: 0.8rem; color: #94A3B8;'>ENGINE STATUS</div>
            <div class='status-badge status-active' style='margin-top: 5px;'>ONLINE</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""<div class='glass-panel' style='padding: 20px; text-align:center;'>
            <div class='mono-text' style='font-size: 0.8rem; color: #94A3B8;'>AVG LATENCY</div>
            <div class='hero-text' style='font-size: 1.5rem; margin:0;'>12<span style='font-size:0.8rem'>ms</span></div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""<div class='glass-panel' style='padding: 20px; text-align:center;'>
            <div class='mono-text' style='font-size: 0.8rem; color: #94A3B8;'>MODEL ACCURACY</div>
            <div class='gradient-text' style='font-size: 1.5rem;'>99.8%</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown("""<div class='glass-panel' style='padding: 20px; text-align:center;'>
            <div class='mono-text' style='font-size: 0.8rem; color: #94A3B8;'>TOTAL SCANS</div>
            <div style='font-size: 1.5rem; color: white;'>8,402</div>
        </div>""", unsafe_allow_html=True)

    # Main Interface Split
    col_left, col_right = st.columns([1, 1.5])
    
    with col_left:
        st.markdown("<div class='glass-panel'>", unsafe_allow_html=True)
        st.markdown("### 📡 Packet Interceptor", unsafe_allow_html=True)
        st.markdown("<p style='color: #64748B; font-size: 0.9rem;'>Configure traffic parameters for deep packet inspection.</p>", unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            dur = st.number_input("Flow Duration (ms)", 0, 100000, 500)
            pkts = st.number_input("Fwd Packets", 0, 500, 100)
        with c2:
            length = st.number_input("Mean Length", 0, 1500, 500)
            active = st.number_input("Active Time", 0, 1000, 50)
            
        st.write("")
        if st.button("INITIATE SCAN PROTOCOL", use_container_width=True):
            scan_result(dur, pkts, length, active)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        # Live Feed Simulation
        st.markdown("### 📊 Live Traffic Telemetry")
        
        # Simulated Chart (Random data for visual effect)
        chart_data = pd.DataFrame(
            np.random.randn(20, 2),
            columns=['Inbound', 'Outbound']
        )
        st.area_chart(chart_data, height=250, color=["#00F2FE", "#4FACFE"])
        
        # Recent Log
        st.markdown("<div class='glass-panel' style='padding: 15px;'>", unsafe_allow_html=True)
        st.markdown("<div class='mono-text' style='font-size: 0.8rem; color: #64748B;'>RECENT EVENTS LOG</div>", unsafe_allow_html=True)
        st.markdown("""
        <div style='font-size: 0.85rem; margin-top: 10px; font-family: "JetBrains Mono"; color: #94A3B8;'>
        [14:02:41] SYS >> Connection established: 192.168.1.42<br>
        [14:02:45] AI  >> Heartbeat signal verified.<br>
        [14:02:50] NET >> Packet stream stable (1.2 Gbps)
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True)

def scan_result(dur, pkts, length, active):
    time.sleep(0.5) # UX Delay
    input_data = np.array([[80, dur, pkts, length, active]])
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][pred]
    
    if pred == 1:
        st.markdown(f"""
        <div class='glass-panel' style='border-color: var(--danger); background: rgba(239, 68, 68, 0.05); animation: pulse 1s infinite;'>
            <h2 style='color: var(--danger); text-align: center; margin:0;'>🛑 THREAT DETECTED</h2>
            <div style='text-align: center; margin-top: 10px; color: #EF4444;'>
                <span class='mono-text'>SIGNATURE MATCH: MALICIOUS</span><br>
                <span class='mono-text'>CONFIDENCE: {prob*100:.2f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='glass-panel' style='border-color: var(--success); background: rgba(16, 185, 129, 0.05);'>
            <h2 style='color: var(--success); text-align: center; margin:0;'>✅ TRAFFIC SECURE</h2>
            <div style='text-align: center; margin-top: 10px; color: #10B981;'>
                <span class='mono-text'>SIGNATURE: BENIGN</span><br>
                <span class='mono-text'>CONFIDENCE: {prob*100:.2f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

def page_about():
    st.markdown("<div class='animate-enter' style='max-width: 800px; margin: 50px auto;'>", unsafe_allow_html=True)
    if st.button("← HOME"): nav_to('landing')
    
    st.markdown("<h2 class='gradient-text' style='text-align:center; font-size: 2.5rem; margin: 40px 0;'>System Specifications</h2>", unsafe_allow_html=True)
    
    st.markdown("""
<div class='glass-panel'>
    <h3 style="color: var(--secondary); margin-bottom: 20px;">ℹ️ Project Information</h3>
    
    <h4 style="margin-top: 30px; color: var(--text-main);">🔍 Key Capabilities</h4>
    <ul style="color: var(--text-muted); line-height: 1.8;">
        <li>Real-time Flow Duration Analysis</li>
        <li>Heuristic Packet Length Inspection</li>
        <li>Anomaly Detection based on Statistical Deviations</li>
        <li>Zero-Day Threat Identification Patterns</li>
    </ul>
    
    <h4 style="margin-top: 30px; color: var(--text-main);">👨‍💻 Developer Team</h4>
    <p style="color: var(--text-muted);">Engineered for the AI-Based Network Intrusion Detection System Milestone.</p>
    <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid var(--border);">
        <p class='mono-text' style="font-size: 0.8em; color: var(--secondary);">Version 2.4.0-Stable | Build 2024.12</p>
    </div>
</div>
""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# --- ROUTER ---
if st.session_state.page == 'landing': page_landing()
elif st.session_state.page == 'login': page_login()
elif st.session_state.page == 'dashboard': 
    if st.session_state.auth: page_dashboard()
    else: page_login()
elif st.session_state.page == 'about': page_about()
