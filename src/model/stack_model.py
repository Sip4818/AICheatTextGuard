import numpy as np


class StackedModel:
    def __init__(self, **kwargs):
        self.preprocessor = kwargs.get("preprocessor")
        self.xgb_model = kwargs.get("xgb_model")
        self.lr_model = kwargs.get("lr_model")
        self.meta_model = kwargs.get("meta_model")

    def predict_proba(self, X):
        X_processed = self.preprocessor.transform(X)
        xgb_preds = self.xgb_model.predict_proba(X_processed)[:, 1]
        lr_preds = self.lr_model.predict_proba(X_processed)[:, 1]
        X_meta = np.column_stack([xgb_preds, lr_preds])
        return self.meta_model.predict_proba(X_meta)
