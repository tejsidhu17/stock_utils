import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve

technology_sectors = {
    "semiconductors": ["NVDA", "AVGO", "MU", "INTC", "AMD", "TXN", "QCOM", "ADI", "MPWR", "MCHP", "NXPI", "ON", "SWKS"],
    "software_infra": ["MSFT", "ORCL", "PLTR", "PANW", "CRWD", "SNPS", "FTNT", "XYZ", "VRSN",
                        "AKAM", "FFIV", "GPN", "GDDY", "GEN", "CPAY", "NTAP"],
    "consumer_electronics": ["AAPL"],
    "semiconductor_equipment": ["LRCX", "AMAT", "KLAC", "TER", "Q"],
    "technology_applications": ["UBER", "CRM", "INTU", "CDNS", "ADBE", "NOW", "ADP", "DDOG", "ADSK",
                                 "PAYX", "ROP", "WDAY", "FICO", "PTC", "TYL"],
    "computer_hardware": ["SNDK", "ANET", "STX", "WDC", "DELL", "SMCI", "HPQ"],
    "communication_equipment": ["CSCO", "CIEN", "LITE", "MSI", "HPE", "ZBRA"],
    "electronic_components": ["GLW", "APH", "TEL", "JBL"],
    "it": ["IBM", "ACN", "FISV", "FIS", "CTSH", "BR", "LDOS", "CDW", "JKHY", "IT", "EPAM"],
    "science_tech_instruments": ["COHR", "KEYS", "GRMN", "TDY", "FTV", "TRMB"]
}

communication_services_sectors = {
    "internet_content_information": ["GOOGL", "META"],
    "entertainment": ["NFLX", "DIS", "WBD", "LYV", "TKO", "FOXA", "NWSA", "PSKY"],
    "telecom_services": ["TMUS", "VZ", "T", "CMCSA", "SATS", "CHTR"],
    "advertising_agencies": ["APP", "OMC", "TTD"],
    "gaming_and_multimedia": ["EA", "TTWO"]
}

financial_sectors = {
    "banks_diversified": ["JPM", "BAC", "WFC", "C", "BK"],
    "credit_services": ["V", "MA", "AXP", "COF", "PYPL", "SYF"],
    "insurance_diversified": ["BRK-B", "AIG", "HIG", "ACGL"],
    "asset_management": ["BLK", "BX", "KKR", "APO", "AMP", "ARES", "STT", "NTRS", "RJF", "TROW", "PFG", "BEN", "IVZ"],
    "financial_data": ["SPGI", "CME", "ICE", "MCO", "COIN", "NDAQ", "MSCI", "CBOE", "FDS"],
    "capital_markets": ["MS", "GS", "SCHW", "HOOD", "IBKR"],
    "insurance_property_casualty": ["PGR", "CB", "TRV", "ALL", "CINF", "WRB", "L", "AIZ", "EG"],
    "banks_regional": ["PNC", "USB", "TFC", "FITB", "HBAN", "MTB", "CFG", "RF", "KEY"],
    "insurance_brokers": ["MRSH", "AON", "AJG", "WTW", "BRO", "ERIE"],
    "insurance_life": ["AFL", "MET", "PRU", "GL"]
}

consumer_cyclical_sectors = {
    "internet_retail": ["AMZN", "DASH", "EBAY"],
    "auto_manufacturers": ["TSLA", "GM", "F"],
    "restaurants": ["MCD", "SBUX", "YUM", "CMG", "DRI", "DPZ"],
    "travel_services": ["BKNG", "ABNB", "RCL", "CCL", "EXPE", "NCLH"],
    "home_improvement": ["HD", "LOW"],
    "apparel_retail": ["TJX", "ROST", "LULU"],
    "lodging": ["MAR", "HLT"],
    "auto_parts": ["ORLY", "AZO", "GPC", "APTV"],
    "specialty_retail": ["TSCO", "CASY", "WSM", "ULTA", "BBY"],
    "residential_construction": ["DHI", "PHM", "LEN", "NVR"],
    "packaging_and_containers": ["SW", "PKG", "AMCR", "IP", "BALL", "AVY"],
    "footwear_and_accessroies": ["NKE", "DECK"],
    "auto_truck_dealerships": ["CVNA"],
    "resorts_and_casinos": ["LVS", "WYNN", "MGM"],
    "luxury_goods": ["TPR"],
    "personal_services": ["ROL"],
    "apparel_manufacturing": ["RL"],
    "leisure": ["HAS"]
}

industrials_sectors = {
    "aerospace_and_defense": ["GE", "RTX", "BA", "LMT", "HWM", "GD", "NOC", "TDG", "LHX", "AXON", "TXT", "HII"],
    "specialty_industrial_machinery": ["GEV", "ETN", "PH", "CMI", "EMR", "ITW", "AME", "ROK", "DOV", "OTIS", "IR",
                                       "XYL", "NDSN", "GNRC", "IEX", "PNR", "AOS"],
    "farm_heavy_construction_machinery": ["CAT", "DE", "PCAR"],
    "railroads": ["UNP", "CSX", "NSC", "WAB"],
    "building_products_and_equipment": ["TT", "JCI", "CARR", "LII", "MAS", "BLDR"],
    "engineering_and_construction": ["PWR", "FIX", "EME", "J"],
    "conglomerates": ["HON", "MMM"],
    "integrated_freight_and_logistics": ["FDX", "UPS", "JBHT", "EXPD", "CHRW"],
    "waste_management": ["WM", "RSG"],
    "electrical_equipment_and_parts": ["VRT", "HUBB"],
    "industrial_distribution": ["GWW", "FAST", "POOL"],
    "airlines": ["UAL", "DAL", "LUV"],
    "specialty_business_services": ["CTAS", "CPRT"],
    "trucking": ["ODFL"],
    "consulting_services": ["VRSK", "EFX"],
    "rental_and_leasing_services": ["URI"],
    "tools_and_accessories": ["SNA", "SWK"],
    "pollution_and_treatment_controls": ["VLTO"],
    "security_and_protection_services": ["ALLE"]
}

consumer_defensive_sectors = {
    "discount_stores": ["WMT", "COST", "TGT", "DG", "DLTR"],
    "beverages_non_alcholic": ["KO", "PEP", "MNST", "KDP"],
    "tobacco": ["PM", "MO"],
    "household_and_personal_products": ["PG", "CL", "KVUE", "KMB", "EL", "CHD", "CLX"],
    "confectioners": ["MDLZ", "HSY"],
    "packaged_foods": ["KHC", "GIS", "MKC", "HRL", "SJM", "CAG", "CPB"],
    "farm_products": ["ADM", "BG", "TSN"],
    "grocery_stores": ["KR"],
    "food_distribution": ["SYY"],
    "beverages_brewers": ["STZ", "TAP"],
    "beverages_wineries_distilleries": ["BF-B"]
}

basic_materials_sectors = {
    "specialty_chemicals": ["LIN", "SHW", "ECL", "APD", "PPG", "LYB", "ALB", "DD", "IFF"],
    "building_materials": ["CRH", "VMC", "MLM"],
    "gold": ["NEM"],
    "copper": ["FCX"],
    "agricultural_inputs": ["CTVA", "CF", "MOS"],
    "steel": ["NUE", "STLD"],
    "chemicals": ["DOW"]
}

utilities_sectors = {
    "regulated_electric": ["NEE", "SO", "DUK", "AEP", "D", "ETR", "XEL", "EXC", "ED", "PEG", "WEC", "PCG", "AEE",
                           "DTE", "CNP", "EIX", "PPL", "FE", "ES", "CMS", "EVRG", "LNT","PNW"],
    "independent_power_producers": ["CEG", "VST", "NRG", "FSLR"],
    "utilities_diversified": ["SRE", "AES"],
    "regulated_gas": ["ATO", "NI"],
    "regulated_water": ["AWK"]
}

real_estate_sectors = {
    "reit_specialty": ["EQIX", "AMT", "DLR", "CCI", "IRM", "SBAC", "WY"],
    "reit_industrial": ["PLD", "PSA", "EXR"],
    "reit_healthcare_facilities": ["WELL", "VTR", "DOC"],
    "reit_retail": ["SPG", "O", "KIM", "REG", "FRT"],
    "reit_residential": ["AVB", "EQR", "UDR", "ESS", "INVH", "MAA", "CPT"],
    "real_estate_services": ["CBRE", "CSGP"],
    "reit_diversified": ["VICI"],
    "reit_office": ["BXP", "ARE"],
    "reit_hotel_motel": ["HST"]
}

energy_sectors = {
    "oil_gas_integrated": ["XOM", "CVX"],
    "oil_gas_e_and_p": ["COP", "EOG", "OXY", "FANG", "DVN", "EQT", "TPL", "EXE", "APA"],
    "oil_gas_refining_and_marketing": ["MPC", "VLO", "PSX"],
    "oil_gas_midstream": ["WMB", "KMI", "TRGP", "OKE"],
    "oil_gas_equipment_services": ["SLB", "BKR", "HAL"]
}

healthcare_sectors = {
    "drug_manufacturers_general": ["LLY", "JNJ", "ABBV", "MRK", "AMGN", "GILD", "PFE", "BMY", "BIIB"],
    "healthcare_plans": ["UNH", "CVS", "ELV", "CI", "HUM", "CNC"],
    "diagnostics_and_research": ["TMO", "DHR", "IDXX", "WAT", "A", "IQV", "MTD", "DGX", "LH", "RVTY", "CRL"],
    "medical_instruments_and_supplies": ["ISRG", "BDX", "RMD", "WST", "SOLV", "COO", "ALGN", "BAX"],
    "medical_devices": ["ABT", "SYK", "MDT", "BSX", "EW", "GEHC", "DXCM", "STE", "ZBH", "PODD"],
    "biotechnology": ["VRTX", "REGN", "INCY", "MRNA", "TECH"],
    "medical_distribution": ["MCK", "COR", "CAH", "HSIC"],
    "medical_care_facilities": ["HCA", "DVA", "UHS"],
    "drug_manufacturers_specialty_generic": ["ZTS", "VTRS"],
    "health_information_services": ["VEEV"]
}

sp500_sectors = {
    "technology": [],
    "communication_services": [],
    "financial": [],
    "consumer_cyclical": [],
    "industrials": [],
    "consumer_defensive": [],
    "basic_materials": [],
    "utilities": [],
    "real_estate": [],
    "energy": [],
    "healthcare": []
}

for sector in technology_sectors.values():
    sp500_sectors["technology"].extend(sector)

for sector in communication_services_sectors.values():
    sp500_sectors["communication_services"].extend(sector)

for sector in financial_sectors.values():
    sp500_sectors["financial"].extend(sector)

for sector in consumer_cyclical_sectors.values():
    sp500_sectors["consumer_cyclical"].extend(sector)

for sector in industrials_sectors.values():
    sp500_sectors["industrials"].extend(sector)

for sector in consumer_defensive_sectors.values():
    sp500_sectors["consumer_defensive"].extend(sector)

for sector in basic_materials_sectors.values():
    sp500_sectors["basic_materials"].extend(sector)

for sector in utilities_sectors.values():
    sp500_sectors["utilities"].extend(sector)

for sector in real_estate_sectors.values():
    sp500_sectors["real_estate"].extend(sector)

for sector in energy_sectors.values():
    sp500_sectors["energy"].extend(sector)

for sector in healthcare_sectors.values():
    sp500_sectors["healthcare"].extend(sector)

sp500 = []
for sector in sp500_sectors.values():
    sp500.extend(sector)

def index_correlation(ticker: str, benchmark: str, start: str, end: str = None, return_type: str = "log"):
    stock = yf.download(ticker, start=start, end=end)
    index = yf.download(benchmark, start=start, end=end)

    if stock.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    if index.empty:
        raise ValueError(f"No data found for benchmark: {benchmark}")
    
    stock_prices = stock["Close"].squeeze().rename(ticker)
    index_prices = index["Close"].squeeze().rename(benchmark)

    data = pd.concat([stock_prices, index_prices], axis=1).dropna()

    if return_type == "log":
        returns = data.apply(lambda x: pd.Series(
            np.log(x/x.shift(1))
        ))
    elif return_type == "normal":
        returns = data.pct_change()
    else:
        raise ValueError("return_type must be 'log' or 'normal'")
    
    returns = returns.dropna()
    correlation = returns[ticker].corr(returns[benchmark])

    return {
        "ticker": ticker,
        "benchmark": benchmark,
        "correlation": correlation,
        "observations": len(returns),
        "returns": returns,
    }

##############################################################################################
# Merton Risk Model Related Functions
##############################################################################################

# Get necessary data for the Merton model from yfinance (volatility, market cap, debt)
def _get_merton_risk_model_data(ticker, period):
    price_data = (yf.download(ticker, period=period))["Close"]

    returns = np.log(price_data/price_data.shift(1)).dropna()
    volatility = (returns.std() * np.sqrt(252)).values[0]

    tick = yf.Ticker(ticker)
    info = tick.info
    market_cap = info["marketCap"]
    balance_sheet = tick.quarterly_balance_sheet
    most_recent_balance_sheet = balance_sheet.iloc[:, 0]
    lt_debt = most_recent_balance_sheet.loc["Long Term Debt And Capital Lease Obligation"]
    st_debt = most_recent_balance_sheet.loc["Current Debt And Capital Lease Obligation"]
    debt = st_debt + (0.5*lt_debt)
    debt = float(debt)

    return volatility, market_cap, debt

# With this data, use the merton risk model to determine the probability of default
# Note, at this point in time, the risk free rate is assumed to be 5%
def _merton_model(market_cap, volatility, debt,  time_to_maturity, r = 0.05):
    A_guess = market_cap + debt
    sigma_A_guess = volatility * (market_cap / (market_cap + debt))

    def equations(x):
        A, sigma_A = x
        d1 = (np.log(A / debt) + (r + 0.5 * sigma_A**2) * time_to_maturity) / (sigma_A * np.sqrt(time_to_maturity))
        d2 = d1 - sigma_A * np.sqrt(time_to_maturity)

        eq1 = market_cap - (A * norm.cdf(d1) - debt * np.exp(-r * time_to_maturity) * norm.cdf(d2))
        eq2 = volatility - ((A / market_cap) * norm.cdf(d1) * sigma_A)
        
        return [eq1, eq2]

    A, sigma_A = fsolve(equations, [A_guess, sigma_A_guess])

    d1 = (np.log(A / debt) + (r + 0.5 * sigma_A**2) * time_to_maturity) / (sigma_A * np.sqrt(time_to_maturity))
    d2 = d1 - sigma_A * np.sqrt(time_to_maturity)
    
    DD = d2
    PD = norm.cdf(-DD)

    return A, sigma_A, DD, PD

# Clean Function to easily call the Merton Model on a specific ticker and for a specific time horizon
def get_merton_risk_model_results(ticker: str, time_to_maturity: int, r: float = 0.05):
    try:
        volatility, market_cap, debt = _get_merton_risk_model_data(ticker, "1y")
        A, sigma_A, DD, PD = _merton_model(market_cap, volatility, debt, time_to_maturity, r)
        print(f"\n--- Merton Model Results for {ticker} ---")
        print(f"Market Cap (Equity): ${market_cap:,.2f}")
        print(f"Equity Volatility: {volatility:.2%}")
        print(f"Debt (Proxy): ${debt:,.2f}")
        print(f"Estimated Asset Value: ${A:,.2f}")
        print(f"Estimated Asset Volatility: {sigma_A:.2%}")
        print(f"Distance to Default (DD): {DD:.2f}")
        print(f"Probability of Default (1Y): {PD:.2%}")
        
    except Exception as e:
        print(f"Error occurred for ticker {ticker}: {e}")
