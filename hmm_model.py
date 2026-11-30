"""Gaussian HMM training, state-count selection, and normality scoring."""
from dataclasses import dataclass
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

@dataclass
class TrainedHMM:
    model: GaussianHMM
    scaler: StandardScaler
    n_states: int
    selection_table: list

def _parameter_count(n_states: int, n_features: int, covariance_type: str = "full") -> int:
    """Number of free parameters used by BIC."""
    # Initial probabilities (K-1) + transition matrix K*(K-1) + means K*D.
    base = (n_states - 1) + n_states * (n_states - 1) + n_states * n_features
    if covariance_type == "full":
        cov = n_states * n_features * (n_features + 1) // 2
    elif covariance_type == "tied":
        cov = n_features * (n_features + 1) // 2
    elif covariance_type == "diag":
        cov = n_states * n_features
    elif covariance_type == "spherical":
        cov = n_states
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")
    return base + cov

def select_and_train(train_values: np.ndarray,
                     state_candidates=(2, 3, 4, 5),
                     random_state=42,
                     n_iter=250) -> TrainedHMM:
    """Fit candidate Gaussian HMMs and select the lowest-BIC model.

    BIC = -2 log(L) + p log(N); lower is preferred.
    Training data must contain only normal operation.
    """
    scaler = StandardScaler()
    x = scaler.fit_transform(np.asarray(train_values, dtype=float))
    n, d = x.shape
    rows, fitted = [], []
    for k in state_candidates:
        model = GaussianHMM(
            n_components=k,
            covariance_type="full",
            n_iter=n_iter,
            tol=1e-3,
            min_covar=1e-4,
            random_state=random_state,
            implementation="log",
        )
        model.fit(x)
        log_likelihood = model.score(x)
        p = _parameter_count(k, d)
        bic = -2.0*log_likelihood + p*np.log(n)
        rows.append({"n_states": k, "log_likelihood": log_likelihood,
                     "parameters": p, "bic": bic, "converged": bool(model.monitor_.converged)})
        fitted.append(model)
    best_index = int(np.argmin([row["bic"] for row in rows]))
    return TrainedHMM(fitted[best_index], scaler, rows[best_index]["n_states"], rows)

def sequence_score(model: GaussianHMM, scaler: StandardScaler,
                   values: np.ndarray) -> float:
    """Return average log-likelihood per time step (comparable across window sizes)."""
    x = scaler.transform(np.asarray(values, dtype=float))
    return float(model.score(x) / len(x))
