from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PersistenceMode = Literal["sql", "disabled"]
Count = Annotated[int, Field(ge=0, lt=2**63)]
CategoryCode = Annotated[int, Field(ge=-(2**63), lt=2**63)]
Duration = Annotated[float, Field(ge=0)]
Probability = Annotated[float, Field(ge=0, le=1)]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_version: str
    persistence: PersistenceMode


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    Administrative: Count
    Administrative_Duration: Duration
    Informational: Count
    Informational_Duration: Duration
    ProductRelated: Count
    ProductRelated_Duration: Duration
    BounceRates: Probability
    ExitRates: Probability
    SpecialDay: Probability
    Month: str = Field(min_length=1)
    OperatingSystems: CategoryCode
    Browser: CategoryCode
    Region: CategoryCode
    TrafficType: CategoryCode
    VisitorType: str = Field(min_length=1)
    Weekend: bool


class PredictionResponse(BaseModel):
    label: Literal[0, 1]
    positive_probability: Probability
    model_version: str
