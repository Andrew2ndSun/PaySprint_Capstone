"""Reproduce the capstone from its frozen adjusted daily bars."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from paysprint.analysis.research import build_observations
from paysprint.analysis.signals import signal_features
from paysprint.trading.engine import strategy_atr, trade_spec

ROOT = Path(__file__).resolve().parent
FEATURES = ["relative_momentum", "trend", "annual_volatility_pct", "atr_pct"]
CLASSES = ["LOSS", "TIMEOUT", "WIN"]
SEED = 590

def inputs():
    root = ROOT / "inputs"
    return {t: pd.read_csv(root / f, index_col="Date", parse_dates=True)
            for t, f in json.loads((root / "manifest.json").read_text()).items()}

def split(rows):
    date, end = rows.decision_date, rows.label_end
    return {
        "train": rows[(date < "2022-01-01") & (end < "2022-01-01")],
        "validation": rows[(date >= "2022-01-01") & (date < "2024-01-01") & (end < "2024-01-01")],
        "test": rows[date >= "2024-01-01"],
    }

def errors(y, p):
    return ((p - (np.asarray(y)[:, None] == np.asarray(CLASSES))) ** 2).sum(axis=1)

def candidates():
    return {
        "Frequency": [("prior", DummyClassifier(strategy="prior"))],
        "Logistic": [(f"C={c}", make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))) for c in (.1, 1, 10)],
        "Forest": [(f"depth={d}", RandomForestClassifier(n_estimators=200, max_depth=d, min_samples_leaf=10, random_state=SEED, n_jobs=1)) for d in (3, 6, 10)],
        "MLP": [(f"alpha={a}", make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=a, max_iter=500,
            random_state=SEED, batch_size=64))) for a in (.01, .1, 1)],
    }

def train():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    frames = inputs()
    bench = frames.pop("SPY")
    obs, skipped = build_observations(frames, bench, "2015-01-01", "2025-12-31", 21, 5.)
    rows = pd.DataFrame([{"ticker": r["ticker"], "decision_date": r["decision_date"], "label_end": r["label_end"],
                          "outcome": r["outcome"], "atr_pct": r["atr_pct"], "net_return_pct": r["return_pct"],
                          **{k: r["features"][k] for k in FEATURES if k != "atr_pct"}} for r in obs])
    parts = split(rows)
    tr, va, te = (parts[k] for k in ("train", "validation", "test"))
    assert tr.label_end.max() < va.decision_date.min()
    assert va.label_end.max() < te.decision_date.min()
    rows["split"] = "purged"
    for k, frame in parts.items():
        rows.loc[frame.index, "split"] = k
    rows.to_csv(out / "labeled_data.csv", index=False)
    trials, frozen = [], {}
    for name, choices in candidates().items():
        scored = []
        for config, model in choices:
            model.fit(tr[FEATURES], tr.outcome)
            assert list(model.classes_) == CLASSES
            score = float(errors(va.outcome, model.predict_proba(va[FEATURES])).mean())
            scored.append((score, config, model))
            trials.append(dict(model=name, config=config, validation_brier=score))
        frozen[name] = min(scored, key=lambda a: a[0])
    winner = min(frozen, key=lambda name: frozen[name][0])
    pd.DataFrame(trials).to_csv(out / "validation_trials.csv", index=False)
    predictions = te[["ticker", "decision_date", "label_end", "outcome"]].copy()
    metrics, losses = {}, {}
    for name, (val, config, model) in frozen.items():
        p = model.predict_proba(te[FEATURES])
        losses[name] = errors(te.outcome, p)
        labels = np.asarray(CLASSES)[p.argmax(axis=1)]
        metrics[name] = dict(config=config, validation_brier=val, test_brier=float(losses[name].mean()),
                             log_loss=float(log_loss(te.outcome, p, labels=CLASSES)),
                             macro_f1=float(f1_score(te.outcome, labels, labels=CLASSES, average="macro")),
                             confusion_matrix=confusion_matrix(te.outcome, labels, labels=CLASSES).tolist())
        for i, c in enumerate(CLASSES):
            predictions[f"{name}_{c}"] = p[:, i]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    diff = pd.Series(losses["MLP"] - losses["Frequency"], index=te.decision_date).groupby(level=0).mean().to_numpy()
    rng = np.random.default_rng(SEED)
    block = 4
    index = (rng.integers(0, len(diff), (5000, int(np.ceil(len(diff)/block)), 1)) + np.arange(block)) % len(diff)
    ci = np.quantile(diff[index.reshape(5000,-1)[:, :len(diff)]].mean(axis=1), [.025,.975])
    payload = dict(splits={k: dict(rows=len(v), dates=v.decision_date.nunique(),
                                first=v.decision_date.min(), last=v.decision_date.max(),
                                outcomes=v.outcome.value_counts().to_dict()) for k,v in parts.items()},
                   metrics=metrics, classes=CLASSES, validation_winner=winner,
                   mlp_minus_frequency=float(diff.mean()), bootstrap_ci=ci.tolist(),
                   supports_hypothesis=bool(ci[1]<0), skipped=skipped, purged=int((rows.split=="purged").sum()),
                   seed=SEED, sklearn=sklearn.__version__,
                   input_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/"inputs").iterdir())})
    (out/"metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    joblib.dump({"models": {k:v[2] for k,v in frozen.items()}, "name":winner}, out/"model.joblib")
    fig, ax = plt.subplots(figsize=(7,3.5))
    pd.crosstab(rows[rows.split!="purged"].split, rows.outcome, normalize="index").reindex(
        index=["train","validation","test"],columns=CLASSES).plot.bar(ax=ax, color=["#b94f51","#7f8791","#24786d"])
    ax.set(ylabel="Share of setups", xlabel="", title="Outcome mix by chronological split")
    ax.tick_params(axis="x",rotation=0)
    fig.tight_layout();fig.savefig(out/"class_mix.png",dpi=170);plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.5))
    ax.bar(metrics.keys(),[m["test_brier"] for m in metrics.values()],color="#24786d")
    ax.set(ylabel="Multiclass Brier score (lower is better)",title="Later-period probability error")
    fig.tight_layout();fig.savefig(out/"brier.png",dpi=170);plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.5))
    ax.plot(frozen["MLP"][2][-1].loss_curve_,color="#24786d")
    ax.set(xlabel="Epoch",ylabel="Training objective",title="MLP training loss")
    fig.tight_layout();fig.savefig(out/"loss.png",dpi=170);plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,3.5))
    p=predictions["MLP_WIN"].to_numpy(); actual=te.outcome.eq("WIN").to_numpy()
    bins=np.minimum((p*5).astype(int),4)
    ax.plot([0,1],[0,1],"--",color="gray",label="Perfect calibration")
    for j in np.unique(bins):
        mask=bins==j; x,y=p[mask].mean(),actual[mask].mean()
        ax.scatter(x,y,color="#24786d");ax.annotate(f"n={mask.sum()}",(x,y),xytext=(5,5),textcoords="offset points")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted target-first probability",
           ylabel="Observed target-first share",title="MLP reliability on later dates")
    ax.legend(loc="lower right");fig.tight_layout();fig.savefig(out/"calibration.png",dpi=170);plt.close(fig)
    print(json.dumps({k:payload[k] for k in ("splits","metrics","bootstrap_ci","validation_winner")},indent=2))

def predict(ticker, date, model_name=None):
    frames=inputs()
    prices=frames[ticker].loc[:date]
    if prices.empty or len(prices)<126:
        raise ValueError("At least 126 earlier completed sessions are required")
    benchmark=frames["SPY"].loc[:prices.index[-1]]
    f=signal_features(prices.Close,benchmark.Close)
    if not f["available"]:
        raise ValueError(f["reason"])
    f["atr_pct"]=strategy_atr(prices)
    data=joblib.load(ROOT/"results/model.joblib")
    model_name=model_name or data["name"]
    p=data["models"][model_name].predict_proba(pd.DataFrame([{k:f[k] for k in FEATURES}]))[0]
    print(json.dumps(dict(ticker=ticker, as_of=f["as_of"], model=model_name,
        probabilities=dict(zip(CLASSES,p.tolist())), status="research_only"),indent=2))

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action", choices=["train","predict"])
    parser.add_argument("--ticker",default="AAPL")
    parser.add_argument("--date",default="2025-12-31")
    parser.add_argument("--model",choices=["Frequency","Logistic","Forest","MLP"])
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action=="train": train()
        else: predict(args.ticker,args.date,args.model)

