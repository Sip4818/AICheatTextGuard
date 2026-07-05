class StackedModel:
    def __init__(self, **kwargs):
        self.preprocessor = kwargs.get("preprocessor")
        self.xgb_model = kwargs.get("xgb_model")
        self.lr_model = kwargs.get("lr_model")
        self.meta_model = kwargs.get("meta_model")

    def predict_proba(self, X):
        return self.meta_model.predict_proba(X)
