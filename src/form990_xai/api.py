"""Optional FastAPI service (``pip install taxguard-xai[api]``).

The model artifact is verified against its SHA-256 manifest *before* it is unpickled, and
every response repeats the interpretation caveat. Run with::

    form990-xai serve --model artifacts/risk_model.joblib
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import INTERPRETATION, __version__
from .model import RiskScreeningModel
from .provenance import verify_artifact_manifest
from .utils import to_jsonable

MAX_ROWS_PER_REQUEST = 5_000


class ScoreRequest(BaseModel):
    filings: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_ROWS_PER_REQUEST)
    relations: list[dict[str, Any]] = Field(default_factory=list, max_length=20 * MAX_ROWS_PER_REQUEST)
    include_explanations: bool = False


class ScoreResponse(BaseModel):
    model_version: str
    interpretation: str
    scores: list[dict[str, Any]]
    explanations: list[dict[str, Any]] = Field(default_factory=list)


def create_app(model_path: str | Path) -> FastAPI:
    path = Path(model_path)
    manifest = verify_artifact_manifest(path)
    model = RiskScreeningModel.load(path, verify=False)  # verified just above
    app = FastAPI(
        title="TaxGuard-XAI scoring API",
        version=__version__,
        description="Review-prioritization scores for Form 990 filings. " + INTERPRETATION + ".",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "integrity_verified": True,
            "artifact_sha256": manifest["sha256"],
            "model_version": model.metadata.get("model_version"),
            "package_version": __version__,
        }

    @app.get("/model")
    def model_card() -> dict[str, Any]:
        keys = (
            "model_version",
            "trained_at",
            "training_rows",
            "training_organizations",
            "training_tax_years",
            "training_prevalence",
            "training_fingerprint",
            "settings",
            "review_threshold",
            "interpretation",
        )
        payload = {key: model.metadata.get(key) for key in keys}
        payload["fusion_weights"] = model.metadata.get("stacking", {}).get("fusion_weights")
        return to_jsonable(payload)

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        try:
            filings = pd.DataFrame(request.filings)
            relations = pd.DataFrame(request.relations) if request.relations else None
            scores, explanations = model.predict(
                filings.drop(columns="label", errors="ignore"),
                relations,
                include_explanations=request.include_explanations,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=422, detail=f"invalid input: {error}") from error
        return ScoreResponse(
            model_version=str(model.metadata.get("model_version")),
            interpretation=INTERPRETATION,
            scores=to_jsonable(scores.to_dict("records")),
            explanations=to_jsonable(explanations),
        )

    return app
