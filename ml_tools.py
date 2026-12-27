"""Tool registry for the ReAct agent. Every tool returns a JSON string.
Failures return {"error": ..., "hint": ...} so the agent can correct itself."""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}
SEED = 42


class ToolError(Exception):
    def __init__(self, message, hint):
        super().__init__(message)
        self.hint = hint


def _load(dataset_name):
    name = str(dataset_name).lower().strip()
    if name not in DATASETS:
        raise ToolError(f"Unknown dataset '{name}'.", f"Use one of {list(DATASETS)}.")
    return name, DATASETS[name]()


def _split(data, test_size=0.2):
    if not 0 < float(test_size) < 1:
        raise ToolError("test_size out of range.", "Use a value such as 0.2.")
    return train_test_split(data.data, data.target, test_size=float(test_size),
                            random_state=SEED, stratify=data.target)


def _model(model_type):
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "svm": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    key = str(model_type).lower().strip()
    if key not in models:
        raise ToolError(f"Unsupported model '{key}'.", f"Use one of {list(models)}.")
    return key, models[key]


def _test_metrics(name, y_true, preds):
    out = {"test_accuracy": round(accuracy_score(y_true, preds), 4),
           "test_macro_f1": round(f1_score(y_true, preds, average="macro"), 4)}
    if name == "breast_cancer":  # label 0 is malignant
        out["malignant_recall"] = round(recall_score(y_true, preds, pos_label=0), 4)
    return out


def _cv(est, X, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = cross_validate(est, X, y, cv=folds, scoring="accuracy", error_score="raise")
    s = res["test_score"]
    return {"cv_mean_accuracy": round(float(s.mean()), 4),
            "cv_std": round(float(s.std(ddof=1)), 4),
            "fold_scores": [round(float(v), 4) for v in s]}


def load_dataset_summary(dataset_name: str) -> str:
    name, d = _load(dataset_name)
    return json.dumps({
        "dataset": name, "n_samples": d.data.shape[0], "n_features": d.data.shape[1],
        "class_counts": np.bincount(d.target).tolist(),
        "class_names": [str(c) for c in d.target_names],
        "missing_values": int(np.isnan(d.data).sum())})


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    name, d = _load(dataset_name)
    key, clf = _model(model_type)
    Xtr, Xte, ytr, yte = _split(d, test_size)
    cv = _cv(clf, d.data, d.target)
    preds = clf.fit(Xtr, ytr).predict(Xte)
    return json.dumps({"model": key, "dataset": name,
                       **_test_metrics(name, yte, preds), **cv})


def tune_hyperparameters(dataset_name: str, model_type: str = "svm") -> str:
    """GridSearchCV on the training split for SVC or a decision tree."""
    name, d = _load(dataset_name)
    key, clf = _model(model_type)
    grids = {
        "svm": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1],
                "svc__kernel": ["rbf", "linear"]},
        "decision_tree": {"max_depth": [2, 3, 4, 6, None],
                          "min_samples_leaf": [1, 3, 5],
                          "criterion": ["gini", "entropy"]},
    }
    if key not in grids:
        raise ToolError(f"No search grid for '{key}'.", "Use svm or decision_tree.")
    Xtr, Xte, ytr, yte = _split(d)
    search = GridSearchCV(clf, grids[key], cv=StratifiedKFold(5, shuffle=True,
                          random_state=SEED), error_score="raise").fit(Xtr, ytr)
    return json.dumps({"model": key, "dataset": name,
                       "best_params": search.best_params_,
                       "best_cv_accuracy": round(float(search.best_score_), 4),
                       **_test_metrics(name, yte, search.predict(Xte))})


def reduce_features(dataset_name: str, method: str = "pca", n_components: int = 5) -> str:
    """PCA or forward sequential selection, fitted inside the pipeline (no leakage)."""
    name, d = _load(dataset_name)
    k, p = int(n_components), d.data.shape[1]
    if not 1 <= k < p:
        raise ToolError(f"n_components={k} is invalid.", f"Use an integer from 1 to {p-1}.")
    method = str(method).lower().strip()
    lr = LogisticRegression(max_iter=1000)
    if method == "pca":
        pipe = make_pipeline(StandardScaler(), PCA(k), lr)
    elif method == "sfs":
        pipe = make_pipeline(StandardScaler(), SequentialFeatureSelector(
            LogisticRegression(max_iter=1000), n_features_to_select=k, cv=3), lr)
    else:
        raise ToolError(f"Unknown method '{method}'.", "Use pca or sfs.")
    Xtr, Xte, ytr, yte = _split(d)
    cv = _cv(pipe, d.data, d.target)
    pipe.fit(Xtr, ytr)
    out = {"dataset": name, "method": method, "n_components": k,
           **_test_metrics(name, yte, pipe.predict(Xte)), **cv}
    if method == "pca":
        out["explained_variance"] = round(float(pipe[1].explained_variance_ratio_.sum()), 4)
    else:
        out["selected_features"] = [str(f) for f in
                                    np.array(d.feature_names)[pipe[1].get_support()]]
    return json.dumps(out)


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden_dims, dropout):
        super().__init__()
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(n_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            n_in = h
        layers.append(nn.Linear(n_in, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01, dropout: float = 0.2, scheduler: str = "cosine") -> str:
    name, d = _load(dataset_name)
    hidden_dim, epochs, lr, dropout = int(hidden_dim), int(epochs), float(lr), float(dropout)
    if hidden_dim < 1 or epochs < 1 or lr <= 0 or not 0 <= dropout < 1:
        raise ToolError("Invalid hyperparameter.",
                        "Need hidden_dim>=1, epochs>=1, lr>0, 0<=dropout<1.")
    if scheduler not in ("cosine", "step", "plateau", "none"):
        raise ToolError(f"Unknown scheduler '{scheduler}'.", "Use cosine, step, plateau or none.")
    torch.manual_seed(SEED)
    Xtr, Xte, ytr, yte = _split(d)
    Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=0.15,
                                            random_state=SEED, stratify=ytr)
    scaler = StandardScaler().fit(Xtr)
    T = lambda X: torch.tensor(scaler.transform(X), dtype=torch.float32)
    Xt, Xv, Xs = T(Xtr), T(Xval), T(Xte)
    yt, yv = torch.tensor(ytr), torch.tensor(yval)
    model = MLP(Xt.shape[1], len(d.target_names), [hidden_dim, max(hidden_dim // 2, 2)], dropout)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    S = torch.optim.lr_scheduler
    sch = {"cosine": lambda: S.CosineAnnealingLR(opt, epochs),
           "step": lambda: S.StepLR(opt, max(epochs // 3, 1), 0.5),
           "plateau": lambda: S.ReduceLROnPlateau(opt, patience=5),
           "none": lambda: None}[scheduler]()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(Xt))
        for batch in order.split(32):
            if len(batch) < 2:  # BatchNorm needs at least 2 samples
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[batch]), yt[batch])
            if not torch.isfinite(loss):
                raise ToolError("NaN or infinite loss.", "Reduce lr, for example to 0.001.")
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        if not np.isfinite(val_loss):
            raise ToolError("NaN or infinite loss.", "Reduce lr, for example to 0.001.")
        if sch is not None:
            sch.step(val_loss) if scheduler == "plateau" else sch.step()
    with torch.no_grad():
        preds = model(Xs).argmax(1).numpy()
    return json.dumps({"framework": "PyTorch", "dataset": name, "hidden_dim": hidden_dim,
                       "epochs": epochs, "lr": lr, "dropout": dropout, "scheduler": scheduler,
                       "final_val_loss": round(val_loss, 4),
                       **_test_metrics(name, yte, preds)})


def cross_validate_model(dataset_name: str, model_type: str) -> str:
    name, d = _load(dataset_name)
    key, clf = _model(model_type)
    return json.dumps({"dataset": name, "model": key, **_cv(clf, d.data, d.target)})


AVAILABLE_TOOLS = {f.__name__: f for f in (
    load_dataset_summary, train_sklearn_model, tune_hyperparameters,
    reduce_features, train_pytorch_mlp, cross_validate_model)}
