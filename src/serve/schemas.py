from pydantic import BaseModel, field_validator, conlist

# 30 features: Time, V1..V28, Amount
FeaturesList = conlist(float, min_length=30, max_length=30)

class PredictRequest(BaseModel):
    features: FeaturesList

    @field_validator("features")
    @classmethod
    def check_order(cls, v):
        # Not enforcing values, just length; order documented in README.
        return v

class PredictResponse(BaseModel):
    prediction: int
    probability: float
