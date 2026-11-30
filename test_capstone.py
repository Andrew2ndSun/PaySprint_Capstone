import unittest
import numpy as np
import pandas as pd
import joblib
from capstone import ROOT, FEATURES, CLASSES, split, errors
from paysprint.trading.engine import realize_trade, trade_spec

class CapstoneTests(unittest.TestCase):
    def test_saved_split_is_purged(self):
        rows = pd.read_csv(ROOT / "results/labeled_data.csv")
        s = split(rows)
        for left,right in (("train","validation"),("validation","test")):
            self.assertLess(s[left].label_end.max(),s[right].decision_date.min())
        self.assertEqual(sum(map(len,s.values())),1290)

    def test_same_day_ambiguity_is_stop(self):
        future=pd.DataFrame({"Open":[100.],"High":[110.],"Low":[90.],"Close":[102.]},
                            index=pd.to_datetime(["2025-01-03"]))
        self.assertEqual(realize_trade(future,trade_spec(100.,5.,21,2.),21)["outcome"],"LOSS")

    def test_saved_models_generate_valid_probabilities(self):
        df=pd.read_csv(ROOT/"results/labeled_data.csv")
        y=df.iloc[:5].outcome
        for model in joblib.load(ROOT/"results/model.joblib")["models"].values():
            p=model.predict_proba(df.iloc[:5][FEATURES])
            self.assertEqual(list(model.classes_),CLASSES)
            self.assertTrue(np.allclose(p.sum(axis=1),1))
            self.assertTrue((p>=0).all())
            self.assertTrue(np.isfinite(errors(y,p)).all())

if __name__ == "__main__":
    unittest.main()
