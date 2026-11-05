# Predictive Screening and Statistical Analysis of Rural Drinking Water Quality in India (JJM Dataset)

**Course:** Data Science (`M23BCA503`) — Assignment 2: Data Science Mini Project  
**Institution:** Maharaja Institute of Technology Mysore (Department of CSE – Artificial Intelligence)  
**Semester / Academic Year:** V Semester | AY 2026–2027  
**Guide:** Prof. Ganpath Singh B., Assistant Professor, Dept. of CSE (AI), MIT Mysore  

---

## Team Details
- **Team Folder:** `Team_01_JJM_Water_Quality_Analysis`
- **Student 1:** `[Student 1 Name]` – `[USN]`
- **Student 2:** `[Student 2 Name]` – `[USN]`

---

## Problem Statement
Under India's **Jal Jeevan Mission (JJM)**, rural drinking water sources are routinely monitored against **Bureau of Indian Standards (BIS) IS 10500:2012** specifications. While Field Test Kits (FTKs) allow rapid on-site measurements of basic physical parameters (`pH`, `TDS`, `turbidity`, `hardness`, `alkalinity`, `chloride`, `residual chlorine`), specialized laboratory assays for trace toxicants (`arsenic`, `fluoride`, `iron`, `nitrate`) and microbiological safety (*E. coli*) require centralized lab testing and 24–48 hours of incubation.

This project applies the complete 8-task Data Science lifecycle to:
1. Audit, clean, and prepare raw rural water-quality surveillance records.
2. Quantify BIS non-compliance patterns and regional/seasonal risk disparities.
3. Build and evaluate a **leakage-free machine learning screening model** that predicts contamination risk (`Safe` vs. `Contaminated`) using **only rapid on-site field measurements and source metadata** to prioritize laboratory testing.

---

## Dataset Description & Original Source Link
- **Dataset Name:** `JJM Water Source Water Quality Data`
- **Platform:** AIKosh (IndiaAI National Datasets Repository)
- **Original Source Link:** https://aikosh.indiaai.gov.in/home/datasets/all
- **Official Programme Portal:** https://ejalshakti.gov.in/WQMIS/ (Department of Drinking Water and Sanitation, Ministry of Jal Shakti, Government of India)
- **Compliance Reference:** Bureau of Indian Standards (BIS) IS 10500:2012 (incl. Amendment No. 1)

> **Data Construction Note:** Because email outreach requesting direct dataset download did not receive a response, `03_Source_Code/dataset_generator.py` constructs a schema-faithful, hydrogeologically calibrated synthetic dataset (`01_Dataset/raw_dataset.csv`: **15,240 raw rows × 26 columns** -> `01_Dataset/cleaned_dataset.csv`: **15,000 clean rows × 27 columns**) spanning 10 Indian states, 32 districts, 95 blocks, 5 source types, and 3 financial years (`2023-24` to `2025-26`).

---

## Project Directory Structure
```text
Team_01_JJM_Water_Quality_Analysis/
├── 01_Dataset/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset.csv
│   └── dataset_source.txt
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── dataset_generator.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── visualization.py
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   ├── correlation_heatmap.png
│   ├── state_contamination_analysis.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── confusion_matrix_roc.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   ├── feature_selection_scores.csv
│   ├── permutation_importance.csv
│   └── model_results.txt
├── 06_Project_Report/
│   ├── Mini_Project_Report.docx
│   └── Mini_Project_Report.pdf
├── 07_Presentation/
│   └── Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

---

## Key Verified Results
- **Data Cleaning (`Task 2`):** Deduplicated `240` duplicate `sample_id` entries, fixed `73` out-of-range sensor anomalies (`pH <= 0`, negative TDS/turbidity/depth), standardized string/date formats, and imputed `4,322` missing cells via `(state_name, source_type)` medians -> `0` nulls in `15,000` clean rows.
- **Statistical & EDA Insights (`Tasks 3–4`):** Overall contamination rate is **38.96%** (mean WQI `52.41`), led by **Assam (69.04%)**, **Rajasthan (65.28%)**, and **West Bengal (48.24%)**. **Open Wells (59.45%)** and **Monsoon samples (46.09%)** exhibit highest risk, while **Piped Water Supply (23.83%)** cuts *E. coli* detection to `1.36%`.
- **Leakage-Free Modeling (`Tasks 5–7`):** Excluding the 5 laboratory confirmation tests (`nitrate`, `fluoride`, `iron`, `arsenic`, `ecoli`), **Hist Gradient Boosting** achieved **Test ROC-AUC = 0.8586**, **Test PR-AUC = 0.8239**, **Accuracy = 0.7813**, and **5-Fold CV ROC-AUC = 0.8470 ± 0.0049**. Lowering the screening cutoff to `0.35` increased contaminated-source **Recall to 75.62%** (`F1 = 0.7261`), reducing False Negatives by **39.9%** (`474 -> 285`).

---

## How to Run the Project
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the end-to-end Python pipeline from the project root:
   ```bash
   python 03_Source_Code/dataset_generator.py
   python 03_Source_Code/data_preprocessing.py
   python 03_Source_Code/visualization.py
   ```
3. Explore or re-run any of the 8 executed notebooks in `02_Jupyter_Notebooks/` using JupyterLab or VS Code.

