from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.config import load_dotenv

load_dotenv()

from app.core.models import Sizing, Timeframe  # noqa: E402
from app.data.errors import AuthError, ProviderError  # noqa: E402
from app.market.context import build_context  # noqa: E402
from app.services.scan import make_provider, provider_name_from_env, run_scan  # noqa: E402

app = FastAPI(title="Stock Intelligence Engine", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _provider():
    return make_provider(provider_name_from_env())


@app.get("/health")
def health():
    return {"status": "ok", "service": "stock-intelligence", "provider": provider_name_from_env()}


@app.get("/api/v1/market/context")
def market_context():
    p = _provider()
    try:
        return build_context(p.index_snapshot())
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/api/v1/signals/{timeframe}")
def signals(
    timeframe: Timeframe,
    exchange: str = Query("NSE", pattern="^(NSE|BSE|NSE\\+BSE)$"),
    limit: int = Query(25, ge=1, le=100),
    include_bse_only: bool = True,
    capital: float = Query(0, ge=0, description="Trading capital in rupees; 0 = no sizing"),
    risk_pct: float = Query(1.0, gt=0, le=5),
    max_position_pct: float = Query(25.0, gt=0, le=100),
):
    """Same pipeline and engine as the dashboard, so both always agree."""
    try:
        sizing = Sizing(capital=capital, risk_pct=risk_pct, max_position_pct=max_position_pct) if capital > 0 else None
        result = run_scan(_provider(), exchange, timeframe, limit, include_bse_only, sizing=sizing)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=f"{exc.category}: {exc}") from exc
    return {
        "provider": result.provider,
        "context": result.context,
        "signals": result.signals,
        "diagnostics": {k: v for k, v in result.diagnostics.items() if k != "failures"},
    }


@app.get("/")
def root():
    return {
        "name": "Stock Intelligence Engine",
        "phase": "Phase 1 - Stocks (read-only research, no order placement)",
        "endpoints": [
            "/health",
            "/api/v1/market/context",
            "/api/v1/signals/INTRADAY?exchange=NSE&limit=25",
            "/api/v1/signals/SWING?exchange=NSE%2BBSE",
        ],
    }
