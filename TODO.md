## Emilie Project - Fraud Detection

1. **Centralized Fraud Detection**: Run Carmen repo, get to know the flow, explore a bit the data and the model training/evaluation.

2. **Explore CAFEIN in how to use it for Anomaly Detection**: Look at the cli_client.py and try to run the MNIST example (client side). How to setup the dataloader, experiment and model.py. Move to the anomaly detection example.

3. **Integrate CAFEIN with Carmen repo**: Try to integrate Carmen repo in CAFEIN for anomaly detection. Start with the MNIST example and then move to the fraud detection data. Use Raspberry Pi as clients. Setup a simple server (can be on the laptop) to collect the model updates from the clients and aggregate them.

(out of CAFEIN scope but needed for the project)
4. **Using the global model from the FL, run the compute_reconstruction_error for detecting anomalies in each client node**: Once the FL is working, use the global model to compute the reconstruction error on the test set and identify anomalies. - inspiration for FedAnalytics (possible use-case?)