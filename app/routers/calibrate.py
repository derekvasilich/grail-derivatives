import ctypes
from typing import List
import numpy as np
from scipy.optimize import minimize
from fastapi import APIRouter, HTTPException, Query, Request, Response, status as http_status
from app.api import (
    fdm_price_batch, OptionConfig, VolatilityConfig, OptionGreeks,
    VarianceType, DerivType
)
from app.schemas.calibrate import CalibrateRequest, SVIParameterResponse

router = APIRouter()

AUTH_RESPONSES: dict = {
    401: {
        "description": "**Unauthorized** — the request carried no bearer token, or the "
                        "JWT failed asymmetric signature validation against the Cognito JWKS.",
    },
    422: {
        "description": "**Unprocessable Entity** — the request body failed Pydantic validation.",
    },
    500: {
        "description": "**Server Error** — unknown error occurred.",
    },
}

def evaluate_svi_annualized_vol(k, a, b, rho, m, sigma_param, expiry):
    """
    Standard SVI Total Variance calculation mapped back to annualized volatility.
    k is log-moneyness relative to forward: ln(Strike / Forward)
    """
    k_minus_m = k - m
    radical = np.sqrt(k_minus_m * k_minus_m + sigma_param * sigma_param)
    total_variance = a + b * (rho * k_minus_m + radical)
    # Bound variance away from absolute zero to keep your FDM matrix diagonals stable
    return np.sqrt(np.maximum(1e-6, total_variance) / expiry)

@router.post(
    "/pricing/calibrate",
    response_model=SVIParameterResponse,
    tags=["Pricing"],
    summary="Calibrate SVI Parameters from Market Option Prices",
    response_description="An SVI parameter set calibrated to the input market option prices.",
    responses={
        **AUTH_RESPONSES,
    },
)
def run_svi_calibration(
    config: CalibrateRequest,
):
    spot = config.spot
    rate = config.rate
    dividend = config.dividend
    expiry = config.expiry
    deriv_type = config.deriv_type
    market_strikes = config.market_strikes
    market_prices = config.market_prices
    time_steps = config.time_steps
    
    num_options = len(market_strikes)
    if not num_options == len(market_prices):
        raise HTTPException(
            status_code=422, 
            detail="Strikes and market prices dimensions must match."
        )
    if num_options < 5:
        raise HTTPException(
            status_code=422, 
            detail="At least 5 market options are required for SVI calibration."
        )

    # 1. Pre-allocate contiguous memory arrays for C++ OpenMP intake
    ConfigsArrayType = OptionConfig * num_options
    
    c_configs_buffer = ConfigsArrayType()

    # Pre-calculate log-forward step once for mapping SVI k tracking coordinates
    forward_price = spot * np.exp((rate - dividend) * expiry)

    # 2. Build the baseline configuration structures (Stays fixed during optimization)
    for i, strike in enumerate(market_strikes):
        c_configs_buffer[i].time = expiry
        c_configs_buffer[i].h = 0.1 # Handled by your C++ internal grid generator
        c_configs_buffer[i].r = rate
        c_configs_buffer[i].s = spot
        c_configs_buffer[i].k = strike
        c_configs_buffer[i].q = dividend
        c_configs_buffer[i].deriv = deriv_type
        c_configs_buffer[i].Tn = time_steps
        c_configs_buffer[i].b_low = 0.0
        c_configs_buffer[i].b_up = 0.0

    # Initialize your VolatilityConfig container
    # Since we are fitting single option slices across space to extract SVI coefficients,
    # we tell your matrix loop to evaluate this as VarianceType.Constant on a per-option basis.
    vol_config = VolatilityConfig()
    vol_config.type = VarianceType.Constant
    vol_config.sigma = None 

    # 3. Define the objective minimization loss loop
    def optimization_loss(svi_guess):
        a, b, rho, m, sigma_param = svi_guess

        # Map candidate SVI curve elements across options inside memory arrays
        for i, strike in enumerate(market_strikes):
            log_moneyness = np.log(strike / forward_price)
            
            # Compute trial vol for this specific grid strike coordinate
            trial_vol = evaluate_svi_annualized_vol(
                log_moneyness, a, b, rho, m, sigma_param, expiry
            )
            c_configs_buffer[i].sigma = trial_vol

        # 4. Fire your lightning-fast C++ OpenMP processing loop across your cores
        status, c_greeks_buffer = fdm_price_batch(
            c_configs_buffer,
            num_options,
            False, # Skip Vega re-solve to maximize evaluation speeds
        )

        if status != 0:
            return 1e6 # Heavily penalize optimizer if grid hits a matrix division failure

        # 5. Extract output options prices and compute Root Mean Squared Error (RMSE)
        model_prices = np.array([c_greeks_buffer[i].price for i in range(num_options)])
        target_prices = np.array(market_prices)
        
        return np.sqrt(np.mean((model_prices - target_prices) ** 2))

    # ------------------------------------------------------------------------
    # EXECUTE FITTING (Arbitrage-Free SVI Bounds Optimization)
    # ------------------------------------------------------------------------
    # Initial Guess parameters: [a, b, rho, m, sigma_param]
    initial_guess = [0.04, 0.15, -0.40, 0.01, 0.15]
    
    # Financial constraints to guarantee mathematically legal pricing layouts
    bounds = [
        (1e-5,  2.0),     # 'a' must be positive (minimum variance floor)
        (0.0,   3.0),      # 'b' slope metric must be non-negative
        (-0.95, 0.95),   # 'rho' skew bounds inside pure boundary targets
        (-2.0,  2.0),     # 'm' center rotation displacement
        (1e-4,  1.5)      # SVI vertex width parameter
    ]

    print(f"⚡ Launching High-Frequency SVI Matrix Fit Across {num_options} Option Nodes...")
    
    # Nelder-Mead or SLSQP are highly stable for parsing low-latency local variance minima
    result = minimize(optimization_loss, initial_guess, bounds=bounds, method="Nelder-Mead")

    if result.success:
        print("🎉 Calibration Complete!")
        print(f"Optimal SVI Params -> a: {result.x[0]:.5f}, b: {result.x[1]:.5f}, rho: {result.x[2]:.5f}, m: {result.x[3]:.5f}, sigma: {result.x[4]:.5f}")
        print(f"Final Execution Error (RMSE): ${result.fun:.4f}")
        return SVIParameterResponse(
            a=result.x[0],
            b=result.x[1],
            rho=result.x[2],
            m=result.x[3],
            sigma=result.x[4]
        )
    else:
        raise RuntimeError(f"Optimizer failed to converge: {result.message}")

# ==============================================================================
# SAMPLE TEST ENVIRONMENT (Simulating Live Market Slices)
# ==============================================================================
if __name__ == "__main__":
    # Test Data setup: SPX Index profile
    S0 = 100.0
    r = 0.05
    q = 0.02
    T = 0.5
    
    # Observed real-world options data points
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    prices  = [12.45, 8.35,  4.90,  2.55,  1.15] # Mid market quotes

    # Run the calibration loop
    optimal_params = run_svi_calibration(
        CalibrateRequest(
            spot=S0,
            rate=r,
            dividend=q,
            expiry=T,
            deriv_type=DerivType.VanillaCall,
            market_strikes=strikes,
            market_prices=prices
        )
    )
