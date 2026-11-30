"""Audit source bars and describe training features without consulting test labels."""
import json
from pathlib import Path
import pandas as pd
from capstone import ROOT, FEATURES, inputs

def main():
    frames=inputs()
    calendar=frames["SPY"].loc["2015":"2025"].index
    audit={}
    for ticker,frame in frames.items():
        rows=frame.loc["2015":"2025"]
        audit[ticker]=dict(sessions=len(rows), missing_sessions=len(calendar.difference(rows.index)),
            duplicate_dates=int(rows.index.duplicated().sum()), blank_cells=int(rows.isna().sum().sum()),
            zero_volume=int(rows.Volume.eq(0).sum()))
    df=pd.read_csv(ROOT/"results/labeled_data.csv")
    train=df[df.split.eq("train")]
    result=dict(source_audit=audit, training_outcomes=train.outcome.value_counts().to_dict(),
        training_feature_medians=train.groupby("outcome")[FEATURES].median().to_dict(),
        training_feature_spearman=train[FEATURES].corr(method="spearman").to_dict())
    out=ROOT/"results/eda.json"
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(out)

if __name__=="__main__":
    main()
