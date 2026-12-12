# SmartEnergy
### Neural Network-Based Household Energy Anomaly Detection

## 1. Project Overview

SmartEnergy is a household electricity monitoring and anomaly detection system developed using an Artificial Neural Network (ANN) Autoencoder.

The model learns normal electricity consumption patterns and identifies unusual energy usage based on reconstruction error. An interactive Streamlit dashboard provides consumption analysis, anomaly detection, and visual insights.

## 2. Objectives

- Analyse household electricity consumption patterns.
- Apply ANN Autoencoder for unsupervised anomaly detection.
- Identify unusual electricity consumption.
- Visualize consumption trends and detected anomalies.
- Develop an interactive energy monitoring dashboard.

## 3. Dataset

**Individual Household Electric Power Consumption Dataset – UCI Machine Learning Repository**

| Parameter | Value |
|---|---:|
| Hourly Records | 34,151 |
| Input Features | 13 |
| Training Records | 17,841 |
| Validation Records | 8,687 |
| Testing Records | 7,623 |

The original dataset is preprocessed and converted into hourly features. The raw dataset is excluded due to its large file size. Refer to `data/dataset_instructions.md` for instructions.

## 4. Methodology

The project uses an **ANN Autoencoder** to learn normal electricity consumption patterns.

**Model Architecture:**

`13 → 32 → 16 → 6 → 16 → 32 → 13`

- **Encoder:** Compresses input features.
- **Latent Space:** Learns a compact representation.
- **Decoder:** Reconstructs the input features.
- **Reconstruction Error:** Measures the difference between actual and reconstructed values.
- **Anomaly Detection:** Flags observations exceeding the validation-based threshold.

**Model Details:**

| Parameter | Value |
|---|---:|
| Input Features | 13 |
| Latent Dimension | 6 |
| Trainable Parameters | 2,163 |
| Anomaly Threshold | 0.4433 |

## 5. System Workflow

`Dataset → Preprocessing → Feature Extraction → Autoencoder Training → Reconstruction Error → Threshold Comparison → Anomaly Detection → Streamlit Dashboard`

## 6. Dashboard Features

| Module | Functionality |
|---|---|
| Dashboard | Consumption overview and statistics |
| Consumption Analysis | Hourly usage trends and visualizations |
| Anomaly Detection | Identifies unusual consumption patterns |
| Insights | Presents observations and analysis summaries |

Additional functionality includes CSV uploads and downloadable anomaly reports.

## 7. Results and Evaluation

| Evaluation Metric | Result |
|---|---:|
| Test Records | 7,623 |
| Test Reconstruction MSE | 0.0511 |
| PCA-6 Reference MSE | 0.2130 |
| Detected Anomalies | 81 |
| Anomaly Percentage | 1.06% |

**Note:** Ground-truth anomaly labels are unavailable in the dataset; therefore, accuracy, precision, recall, and F1-score are not reported.

## 8. Technologies Used

- Python
- TensorFlow and Keras
- Pandas and NumPy
- Matplotlib
- Streamlit
- Jupyter Notebook

## 9. Installation and Execution

**Step 1: Clone the repository**

```bash
git clone https://github.com/pratu1805/SmartEnergy_SC_Mini_Project.git
```

**Step 2: Navigate to the project directory**

```bash
cd SmartEnergy_SC_Mini_Project
```

**Step 3: Create a virtual environment**

```bash
python3 -m venv .venv
```

**Step 4: Activate the virtual environment**

For macOS/Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

**Step 5: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 6: Run the application**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

The trained model is included in the repository; retraining is not required.

## 10. Repository Structure

```text
SmartEnergy_SC_Mini_Project/
│
├── app.py
├── README.md
├── requirements.txt
├── run_project.sh
│
├── data/
├── models/
├── src/
├── notebooks/
├── results/
├── tests/
└── documentation/
```

## 11. Project Demo

▶ [Watch SmartEnergy Demo Video](https://drive.google.com/file/d/1HIaxPcFL8Y_2LkeAdCrGpau18Eg04VZK/view?usp=sharing)

## 12. Limitations

- Detected anomalies indicate unusual patterns, not necessarily electrical faults.
- The dataset does not contain ground-truth anomaly labels.
- Results depend on input data quality and preprocessing.

## 13. References

1. [UCI – Individual Household Electric Power Consumption Dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
2. [TensorFlow Documentation](https://www.tensorflow.org/)
3. [Streamlit Documentation](https://docs.streamlit.io/)