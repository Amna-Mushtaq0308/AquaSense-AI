# AquaSense AI – Water Potability Prediction

## Project Overview
AquaSense AI is a machine learning project that predicts whether water is potable (suitable for drinking) or non-potable based on water quality parameters.

The project provides an interactive dashboard built with Streamlit to explore the dataset, evaluate machine learning models, and make predictions.

## Features
- Interactive Streamlit dashboard
- K-Nearest Neighbors (KNN) prediction module
- Neural Network module
- Model performance evaluation
- Accuracy, Precision, Recall, and F1-score
- Confusion matrix visualization
- Dataset exploration and visualization
- Water potability prediction form

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Machine Learning

## Project Structure

```text
AquaSense-AI/
│
├── app.py
├── main.py
├── Knn_module.py
├── Module_C_Neural_Network/
├── Watera.csv
├── Water_Quality_Processed_Data.zip
└── .streamlit/
```

## Installation

Install the required Python libraries:

```bash
py -m pip install streamlit pandas numpy plotly scikit-learn
```

## How to Run

Open the project folder in VS Code and run:

```bash
py -m streamlit run app.py
```

The application will open in your web browser.

## Purpose
The purpose of AquaSense AI is to demonstrate how machine learning can be used to analyze water quality data and predict water potability.

**Note:** Predictions are for educational purposes and should not replace laboratory water-quality testing.
