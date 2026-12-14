
from pydantic import BaseModel, Field

class CalibrateRequest(BaseModel):
    spot: float = Field(..., description="Current underlying asset spot price (S).", examples=[100.0])
    rate: float = Field(..., description="Continuously-compounded risk-free interest rate (decimal, e.g. 0.1 = 10%).", examples=[0.1])
    dividend: float = Field(..., description="Continuous dividend payout yield (decimal, e.g. 0.02 = 2%).", examples=[0.0])
    expiry: float = Field(..., description="Time to maturity in years (T).", examples=[1.0])
    deriv_type: int = Field(..., description="Type of derivative (e.g., DerivType.VanillaCall).")
    market_strikes: list = Field(..., description="List of observed strikes.")
    market_prices: list = Field(..., description="List of target observed market midpoint prices.")
    time_steps: int = Field(100, description="Tn grid depth.")

class SVIParameterResponse(BaseModel):
    """The SVI parameter set returned by the calibration route."""

    a: float = Field(..., description="SVI parameter 'a' (intercept).", examples=[0.04])
    b: float = Field(..., description="SVI parameter 'b' (slope).", examples=[0.1])
    rho: float = Field(..., description="SVI parameter 'rho' (correlation).", examples=[-0.5])
    m: float = Field(..., description="SVI parameter 'm' (location).", examples=[0.0])
    sigma: float = Field(..., description="SVI parameter 'sigma' (volatility of volatility).", examples=[0.2])
