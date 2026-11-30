# Assignment Report: Anomaly Detection with Hidden Markov Models

## 1. Introduction, Problem Statement, and Objectives
Industrial equipment frequently operates across multiple latent regimes (such as idle, steady load, and high-load states), producing multimodal and temporally correlated sensor streams. Simple static thresholds fail when faults manifest as gradual drifts, abnormal oscillations, or joint multi-sensor shifts that stay within overall marginal ranges.

The objective of this project is to build and evaluate an unsupervised sequential anomaly detector for machine sensor telemetry using a Gaussian Hidden Markov Model (HMM). Specifically, the system aims to:
1. Learn normal temporal and multimodal sensor dynamics exclusively from healthy operating observations.
2. Automatically select the number of hidden operating states using the Bayesian Information Criterion (BIC).
3. Calibrate a likelihood-based anomaly threshold from normal training windows without accessing test labels.
4. Detect anomalous intervals in a continuous test stream via sliding windows and evaluate sample-level detection performance.

## 2. Dataset and features
A reproducible synthetic machine sensor dataset is provided. The model uses:
- **Vibration:** a simulated vibration amplitude in arbitrary units.
- **Temperature delta:** deviation from a nominal temperature, in arbitrary units.

The training set contains 6,000 normal observations. The test stream contains 4,200 observations, including four injected fault episodes: vibration spikes, temperature drift, unstable oscillation, and sensor bias. Ground-truth labels are reserved for evaluation.

## 3. HMM theory
An HMM contains hidden states \(Z_t\) and observed feature vectors \(X_t\). The state evolves according to a transition matrix:
\[
P(Z_t=j\mid Z_{t-1}=i)=a_{ij}.
\]
Each hidden state has a Gaussian emission distribution:
\[
X_t\mid Z_t=j \sim \mathcal{N}(\mu_j,\Sigma_j).
\]
The hidden states represent latent operating regimes. The model learns the initial-state probabilities, transition probabilities, means, and covariance matrices from normal data.

For a sequence \(X_{1:T}\), the HMM computes:
\[
\log P(X_{1:T}\mid\theta).
\]
A low log-likelihood indicates that the observed sequence is poorly explained by the learned normal-operation model.

## 4. Preprocessing and training
A `StandardScaler` is fitted on the normal training observations only. The same transformation is applied to calibration and test data to avoid information leakage. Candidate full-covariance Gaussian HMMs are trained using `hmmlearn`.

## 5. Model selection
The experiment evaluates 2, 3, 4, and 5 hidden states. The Bayesian Information Criterion is used:
\[
BIC=-2\log L+p\log N,
\]
where \(L\) is the fitted sequence likelihood, \(p\) is the approximate number of free model parameters, and \(N\) is the number of training observations. The candidate with the smallest BIC is selected. This gives a principled trade-off between explaining distinct normal operating modes and avoiding unnecessary model complexity.

**Selected number of hidden states:** **4** (BIC = `6961.2351`), selected from candidates `{2, 3, 4, 5}`:

| Hidden States | Log-Likelihood | Free Parameters | BIC | Converged |
| :---: | :---: | :---: | :---: | :---: |
| 2 | -8055.3773 | 13 | 16223.8484 | True |
| 3 | -8054.0025 | 23 | 16308.0939 | True |
| **4** | **-3328.3761** | **35** | **6961.2351** | **True** |
| 5 | -3321.6393 | 49 | 7069.5547 | True |

Although the synthetic generator simulates three nominal operating modes with slow sinusoidal drift, the 3-state EM fit (`random_state=42`) converged to a local optimum with log-likelihood `-8054.0025`, whereas the 4-state model captured the normal operating regimes (`log_likelihood = -3328.3761`) and achieved the lowest BIC (`6961.2351`). The full table is saved in `results/model_selection.csv` and `results/summary.json`.

## 6. Threshold calibration
The normal training series is divided into overlapping windows of 80 observations, with a calibration stride of 20 (297 normal training windows). For each window, the score is the average log-likelihood:
\[
s(W)=\frac{1}{|W|}\log P(W\mid\theta).
\]
The anomaly threshold is the 1st percentile of these normal-window scores:
\[
\tau=Q_{0.01}\{s(W_i^{normal})\} = -1.3296.
\]
A test window is flagged when \(s(W)<\tau\). Using average log-likelihood makes scores comparable for equal or differing window lengths. The lower-tail percentile calibrates the detector from normal data and provides a controllable false-alarm trade-off.

## 7. Sliding-window detection
An 80-observation window is moved through the test stream in chronological order with a stride of 10 (413 windows evaluated; 91 windows flagged anomalous). Every window is scored independently. If a window falls below the threshold, all samples covered by that window are marked anomalous. Overlapping window decisions are combined using logical OR. This provides sample-level anomaly regions suitable for visualization.

## 8. Evaluation
The script compares sample-level predictions with the synthetic test labels and reports:
- **Precision:** fraction of flagged samples that are truly anomalous (`0.4699`).
- **Recall:** fraction of anomalous samples detected (`1.0000`).
- **F1-score:** harmonic mean of precision and recall (`0.6394`).
- **Accuracy:** fraction of all samples classified correctly (`0.8321`).

Observed sample-level confusion matrix and metrics (`results/summary.json`):

| Metric | Value |
| :--- | :---: |
| True Positives (TP) | 625 |
| False Positives (FP) | 705 |
| False Negatives (FN) | 0 |
| True Negatives (TN) | 2870 |
| Precision | 0.4699 |
| Recall | 1.0000 |
| F1-score | 0.6394 |
| Accuracy | 0.8321 |

All four injected fault episodes (`[650, 790)`, `[1450, 1630)`, `[2500, 2635)`, and `[3400, 3570)`, totaling 625 anomalous samples) were fully detected with zero false negatives (`recall = 1.0000`). Sample-level false positives (`FP = 705`) reflect two expected effects: (1) window boundary dilation from OR-combining overlapping 80-sample windows around each fault episode, and (2) two brief normal-stream false-alarm regions (`[1920, 2010)` and `[3970, 4050)`), consistent with calibrating the threshold at the 1st percentile of normal training windows.

## 9. Visualization
`results/anomaly_detection.png` overlays vibration and temperature readings with detected anomaly regions in red and injected ground-truth regions in gold. `results/model_selection.png` plots BIC against the number of hidden states. These figures communicate both detection behavior and the model-selection decision.

## 10. Limitations
- **Single-Start EM Local Optima:** Fitting one EM initialization (`random_state=42`) per candidate state count caused `k=3` to converge to a suboptimal likelihood (`-8054.0025`), leading BIC to prefer `k=4` (`-3328.3761`). Multi-start EM initialization could reduce sensitivity to initialization.
- **Window Boundary Dilation:** OR-combining overlapping 80-sample windows guarantees full fault coverage (`recall = 1.0000`) but widens detected intervals around episode boundaries (`535` of `705` false-positive samples), lowering sample-level precision (`0.4699`).
- **Gaussian Emission & Synthetic Data Scope:** The model assumes Gaussian within-state emissions and is evaluated on a controlled two-channel synthetic dataset; real industrial deployment requires domain validation and independent holdout calibration.

## 11. Conclusion
The project demonstrates how a Gaussian HMM can represent temporal operating modes and how sequence likelihood can be converted into an anomaly score. Training exclusively on normal data, calibrating a lower-tail threshold, and applying it to overlapping streaming windows creates a practical baseline for predictive-maintenance monitoring. Before industrial use, the detector should be validated on real machine data, calibrated on a separate normal validation period, and monitored for sensor drift and changing operating conditions.

## 12. Reproducibility
Run:
```bash
python -m pip install -r requirements.txt
python main.py
```
The synthetic data is deterministic and can be regenerated using `python generate_data.py`.
