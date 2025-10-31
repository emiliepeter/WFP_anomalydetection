# CERN - World Food Programme Partnership
# AI for Anomaly Detection

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install libraries:
```bash
pip3 install -r requirements.txt
```

3. Train and evaluate the machine learning model:
```bash
python3 main.py
```

It creates the `logs` and `ml_training_parameters` directories, in which you will find: 
- A log file with information about the machine learning training and evaluation phases.
- The related machine learning model parameters after the training and evaluation phases for future use (inference and plotting purposes).

4. Generate plots:
```bash
python3 scripts/generate_plots.py
```

It creates the `output/plots` directory, in which you will find some plots about the machine learning model performance.

5. Generate SHAP explainability plots:
```bash
python3 scripts/generate_shap_explainability.py
```

It creates the `output/shap` directory, in which you will find some plots about the machine learning model SHAP explainability.
