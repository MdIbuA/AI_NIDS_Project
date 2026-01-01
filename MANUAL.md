# Technical Implementation Manual

## 1. Introduction
This document serves as the primary implementation guide for the AI-Powered Network Intrusion Detection System (NIDS). It outlines the necessary environment prerequisites, installation procedures, and execution steps required to deploy the Machine Learning model and the real-time monitoring dashboard.

## 2. Environment Setup & Prerequisites
To ensure successful deployment, the host machine must meet the following software requirements:

### 2.1 Core Software
1. **Python Interpreter (v3.8 or higher)**
   - Source: Official Python Website
   - Critical Configuration: During installation, ensure the checkbox "Add Python to PATH" is selected.
2. **Integrated Development Environment (IDE)**
   - Recommended: Visual Studio Code (VS Code)
   - Alternative: PyCharm or Jupyter Notebook

### 2.2 System Tools
- Command Line Interface: Windows Command Prompt (cmd), PowerShell, or macOS/Linux Terminal.

## 3. Installation & Configuration

### 3.1 Workspace Initialization
1. Navigate to your Desktop or preferred directory.
2. Create a new directory named `AI_NIDS_Project`.
3. Launch VS Code and open this directory.

### 3.2 Dependency Management
The project relies on specific Python libraries for data processing, machine learning, and visualization.
```bash
pip install pandas numpy scikit-learn streamlit seaborn matplotlib
```

**Library Overview:**
- `pandas` & `numpy`: Data manipulation.
- `scikit-learn`: Random Forest algorithm.
- `streamlit`: Web-based dashboard UI.
- `seaborn` & `matplotlib`: Data visualization.

## 4. Source Code Integration

### 4.1 Script Creation
1. Inside `AI_NIDS_Project`, create `nids_main.py`.
2. Populate with the provided Python source code.
3. Save the file.

## 5. Data Management Strategy

### 5.1 Simulation Mode (Default)
Built-in data simulator using numpy. No action required.

### 5.2 Production Mode (Real-World Data)
To use CIC-IDS2017 benchmark dataset:
1. Download CSV from UNB CIC Dataset Repository.
2. Move `.csv` to `AI_NIDS_Project`.
3. Update `load_data()` in `nids_main.py`.

## 6. Execution & Operation
1. Ensure terminal path is `AI_NIDS_Project`.
2. Run:
   ```bash
   streamlit run nids_main.py
   ```
3. Access at `http://localhost:8501`.

**Operational Workflow:**
1. **Dashboard Overview**: Review project description.
2. **Model Training**: Click "Train Model Now".
3. **Live Simulation**: Use "Live Traffic Simulator".

## 7. References
- Python.org
- CIC-IDS2017
- Streamlit Documentation
- Scikit-Learn

## 8. Troubleshooting
- `streamlit` not recognized: Check PATH.
- `ModuleNotFoundError`: Run pip install.
