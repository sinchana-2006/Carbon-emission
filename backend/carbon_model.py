# backend/carbon_model.py
"""
Unified Intelligent Carbon Emission Model
- Modes: "individual", "industry", "national"
- Uses OWID national dataset if present (owid-co2-data.csv placed in same folder)
- Provides forecasts (SARIMAX), anomaly detection, and personalized recommendations
- JSON-serializable outputs suitable for API responses
"""

import os
import math
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional, Iterable, Tuple
import warnings
warnings.filterwarnings("ignore")

# Forecasting libs
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# --------------------------
# CONFIG / PATHS
# --------------------------
# Detect environment
try:
    MODULE_DIR = os.path.dirname(__file__)
except NameError:
    MODULE_DIR = os.getcwd()  # fallback for notebooks

OWID_FILENAME = "owid-co2-data.csv"
OWID_PATH = os.path.join(MODULE_DIR, OWID_FILENAME)
FITTED_MODEL_PATH = os.path.join(MODULE_DIR, "fitted_model.pkl")


EMISSION_FACTORS = {
    "Electricity": 0.82,  # kg CO2 per kWh
    "Diesel": 2.68,       # kg CO2 per L
    "Gas": 2.31,          # kg CO2 per L
    "Petrol": 2.31        # kg CO2 per L (approx)
}

# --------------------------
# Utility: load OWID national data
# --------------------------
def load_owid_data(country: str = "India") -> Optional[pd.DataFrame]:
    """Load OWID CO2 data for a given country. Returns DataFrame with Date & Total_CO2 and components, or None."""
    if not os.path.exists(OWID_PATH):
        return None
    df = pd.read_csv(OWID_PATH)
    if "country" not in df.columns:
        return None
    df_country = df[df["country"].str.lower() == country.lower()].copy()
    if df_country.empty:
        return None
    # ensure columns exist - fallback to zeros
    for col in ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2", "other_industry_co2"]:
        if col not in df_country.columns:
            df_country[col] = 0.0
    df_country["Date"] = pd.to_datetime(df_country["year"], format="%Y")
    df_country["Total_CO2"] = df_country["coal_co2"].fillna(0) + df_country["oil_co2"].fillna(0) + df_country["gas_co2"].fillna(0) + df_country["cement_co2"].fillna(0) + df_country["flaring_co2"].fillna(0) + df_country["other_industry_co2"].fillna(0)
    out = df_country[["Date", "Total_CO2", "coal_co2", "oil_co2", "gas_co2"]].reset_index(drop=True)
    return out

# --------------------------
# Synthetic industry generator (for testing/demo)
# --------------------------
def generate_synthetic_industry(months: int = 36, start_date: str = "2022-01-01", seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range(start=start_date, periods=months, freq="M")
    electricity = np.random.randint(9000, 15000, size=months) + (np.linspace(0, 500, months)).astype(int)
    diesel = np.random.randint(400, 900, size=months) + (np.linspace(0, 50, months)).astype(int)
    gas = np.random.randint(200, 500, size=months) + (np.sin(np.arange(months)/3)*30).astype(int)
    petrol = np.random.randint(100, 400, size=months)
    renewable = np.random.randint(500, 2000, size=months)
    production = np.random.randint(800, 1200, size=months)

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Electricity_kWh": electricity,
        "Diesel_Liters": diesel,
        "Gas_Liters": gas,
        "Petrol_Liters": petrol,
        "Renewable_kWh": renewable,
        "Production_Units": production
    })
    return df

# --------------------------
# Industry data preparation & CO2 calc
# --------------------------
def prepare_industry_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and compute CO2 components (tonnes). Returns dataframe with computed columns."""
    dfc = df.copy()
    required = {"Date", "Electricity_kWh", "Diesel_Liters", "Gas_Liters"}
    if not required.issubset(set(dfc.columns)):
        missing = required - set(dfc.columns)
        raise ValueError(f"Missing required columns: {missing}")
    dfc["Date"] = pd.to_datetime(dfc["Date"])
    # numeric conversion & fill
    for col in ["Electricity_kWh", "Diesel_Liters", "Gas_Liters", "Petrol_Liters", "Renewable_kWh", "Production_Units"]:
        if col in dfc.columns:
            dfc[col] = pd.to_numeric(dfc[col], errors="coerce").fillna(0.0)
        else:
            dfc[col] = 0.0
    # compute CO2 (tonnes)
    dfc["Electricity_CO2"] = dfc["Electricity_kWh"] * EMISSION_FACTORS["Electricity"] / 1000.0
    dfc["Diesel_CO2"] = dfc["Diesel_Liters"] * EMISSION_FACTORS["Diesel"] / 1000.0
    dfc["Gas_CO2"] = dfc["Gas_Liters"] * EMISSION_FACTORS["Gas"] / 1000.0
    dfc["Petrol_CO2"] = dfc["Petrol_Liters"] * EMISSION_FACTORS["Petrol"] / 1000.0
    dfc["Renewable_CO2_Saved"] = dfc["Renewable_kWh"] * EMISSION_FACTORS["Electricity"] / 1000.0
    dfc["Total_CO2"] = dfc["Electricity_CO2"] + dfc["Diesel_CO2"] + dfc["Gas_CO2"] + dfc["Petrol_CO2"] - dfc["Renewable_CO2_Saved"]
    dfc["Total_CO2"] = dfc["Total_CO2"].clip(lower=0.0)
    # intensity
    dfc["CO2_Intensity"] = np.where(dfc["Production_Units"]>0, dfc["Total_CO2"] / dfc["Production_Units"], np.nan)
    dfc = dfc.sort_values("Date").reset_index(drop=True)
    return dfc

# --------------------------
# Individual payload preparation
# --------------------------
def prepare_individual_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    F = {
        "car_km": 0.192, "bike_km": 0.09, "bus_km": 0.082,
        "short_flight": 250.0, "long_flight": 1100.0,
        "electricity_kwh": 0.82, "lpg_kg": 2.9,
        "meat_meal": 5.0, "item_bought": 30.0,
        "recycled_kg": -1.0
    }
    car_km = float(payload.get("car_km", 0))
    bike_km = float(payload.get("bike_km", 0))
    bus_km = float(payload.get("bus_km", 0))
    short_flights = float(payload.get("short_flights", 0))
    long_flights = float(payload.get("long_flights", 0))
    electricity_kwh = float(payload.get("electricity_kwh", 0))
    lpg_kg = float(payload.get("lpg_kg", 0))
    meat_meals = float(payload.get("meat_meals_per_month", 0))
    items = float(payload.get("items_bought_per_month", 0))
    recycled = float(payload.get("waste_recycled_kg", 0))

    transport = car_km*F["car_km"] + bike_km*F["bike_km"] + bus_km*F["bus_km"] + short_flights*F["short_flight"] + long_flights*F["long_flight"]
    energy = electricity_kwh*F["electricity_kwh"] + lpg_kg*F["lpg_kg"]
    food = meat_meals * F["meat_meal"]
    lifestyle = items * F["item_bought"]
    recycled_saving = recycled * F["recycled_kg"]

    total_kg = transport + energy + food + lifestyle + recycled_saving
    total_tonnes = round(max(total_kg, 0.0) / 1000.0, 3)

    breakdown = {
        "Transport_kg": round(transport, 2),
        "Energy_kg": round(energy, 2),
        "Food_kg": round(food, 2),
        "Lifestyle_kg": round(lifestyle, 2),
        "Recycled_kg": round(recycled_saving, 2)
    }
    return {"Total_CO2_tonnes": total_tonnes, "Breakdown_kg": breakdown}

# --------------------------
# Forecasting helpers (SARIMAX)
# --------------------------
def prepare_series_for_forecast(df: pd.DataFrame) -> pd.Series:
    s = pd.Series(df["Total_CO2"].values, index=pd.to_datetime(df["Date"]))
    return s

def train_sarimax(y: pd.Series, order=(1,1,1), seasonal_order=(0,1,1,12)):
    model = SARIMAX(y, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def train_and_maybe_save(df: pd.DataFrame, test_months: int = 6, save_path: Optional[str] = FITTED_MODEL_PATH) -> Tuple[Dict[str,Any], Any]:
    """
    Train SARIMAX on historical data (fallback to mean model for short series).
    Returns metrics dict and fitted model (trained on full series).
    """
    y = prepare_series_for_forecast(df)
    if len(y) < 12:
        # fallback mean model
        class MeanModel:
            def __init__(self, mean): 
                self.mean = float(mean)
            def get_forecast(self, steps=6):
                import pandas as pd
                preds = pd.Series([self.mean]*steps)
                class P: 
                    predicted_mean = preds
                return P
            def get_prediction(self, start, end):
                import pandas as pd
                preds = pd.Series([self.mean]*(end-start+1))
                class P: 
                    predicted_mean = preds
                return P
        metrics = {"MAE": None, "RMSE": None, "note": "mean fallback"}
        fitted = MeanModel(y.mean() if len(y)>0 else 0.0)
        # do not save mean model
        return metrics, fitted
    # train on train partition
    train = y[:-test_months]
    test = y[-test_months:]
    # fixed orders for speed; could grid-search if time allows
    order = (1,1,1)
    seasonal_order = (0,1,1,12)
    try:
        fitted_train = train_sarimax(train, order=order, seasonal_order=seasonal_order)
        preds = fitted_train.get_forecast(steps=test_months).predicted_mean
        mae = float(mean_absolute_error(test.values, preds.values))
        rmse = float(math.sqrt(mean_squared_error(test.values, preds.values)))
        metrics = {"MAE": mae, "RMSE": rmse, "Order": order, "Seasonal": seasonal_order}
    except Exception:
        metrics = {"MAE": None, "RMSE": None, "note": "training error - metrics unavailable"}
    # train on full dataset
    fitted_full = train_sarimax(y, order=order, seasonal_order=seasonal_order)
    # optionally save
    if save_path:
        try:
            joblib.dump(fitted_full, save_path)
        except Exception:
            pass
    return metrics, fitted_full

def forecast_with_model(fitted_model: Any, df: pd.DataFrame, months_to_predict: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return full history+future forecast DataFrame and separate future DataFrame (Dates as YYYY-MM-DD)."""
    y = prepare_series_for_forecast(df)
    # in-sample predict
    try:
        in_sample = fitted_model.get_prediction(start=0, end=len(y)-1).predicted_mean
    except Exception:
        in_sample = pd.Series(y.values, index=y.index)
    # forecast
    try:
        fc = fitted_model.get_forecast(steps=months_to_predict).predicted_mean
        fc_index = pd.date_range(start=y.index[-1] + pd.offsets.MonthEnd(1), periods=months_to_predict, freq="M")
        future_series = pd.Series(fc.values, index=fc_index)
    except Exception:
        fc_index = pd.date_range(start=y.index[-1] + pd.offsets.MonthEnd(1), periods=months_to_predict, freq="M")
        future_series = pd.Series([float(y.values[-1])] * months_to_predict, index=fc_index)
    hist_df = pd.DataFrame({"Date": y.index, "Predicted_CO2": np.round(in_sample.values, 3)})
    future_df = pd.DataFrame({"Date": future_series.index, "Predicted_CO2": np.round(future_series.values, 3)})
    all_df = pd.concat([hist_df, future_df], ignore_index=True)
    all_df["Date"] = pd.to_datetime(all_df["Date"]).dt.strftime("%Y-%m-%d")
    future_df["Date"] = pd.to_datetime(future_df["Date"]).dt.strftime("%Y-%m-%d")
    return all_df, future_df

# --------------------------
# Anomaly detection
# --------------------------
def detect_anomalies(df: pd.DataFrame, window: int = 3, z_threshold: float = 2.0) -> pd.DataFrame:
    s = prepare_series_for_forecast(df).to_frame(name="Emission").reset_index()
    s.columns = ["Date", "Emission"]
    s["rolling_mean"] = s["Emission"].rolling(window=window, center=True, min_periods=1).mean()
    s["rolling_std"] = s["Emission"].rolling(window=window, center=True, min_periods=1).std().fillna(0.0)
    s["z"] = (s["Emission"] - s["rolling_mean"]) / s["rolling_std"].replace(0, np.nan)
    s["z"] = s["z"].fillna(0.0)
    anomalies = s[np.abs(s["z"]) > z_threshold][["Date", "Emission", "z"]].copy()
    anomalies.columns = ["Date", "Total_CO2", "Z_Score"]
    anomalies["Date"] = pd.to_datetime(anomalies["Date"]).dt.strftime("%Y-%m-%d")
    anomalies = anomalies.reset_index(drop=True)
    return anomalies

# --------------------------
# Personalized Recommendation Engine (industry & individual)
# --------------------------
INDUSTRY_ACTION_TEMPLATES = [
    {"id":"rooftop_solar","name":"Install rooftop solar + storage","targets":["Electricity"],"impact_pct_range":(0.15,0.40),"feasibility_base":0.7,"sdg":[7,13]},
    {"id":"led_and_controls","name":"LED retrofit + lighting controls","targets":["Electricity"],"impact_pct_range":(0.05,0.15),"feasibility_base":0.9,"sdg":[7,12]},
    {"id":"energy_audit","name":"Comprehensive energy audit & process optimization","targets":["Electricity","Gas"],"impact_pct_range":(0.08,0.25),"feasibility_base":0.6,"sdg":[9,13]},
    {"id":"fleet_opt","name":"Fleet optimization & partial electrification","targets":["Diesel","Petrol"],"impact_pct_range":(0.15,0.45),"feasibility_base":0.5,"sdg":[11,9,13]},
    {"id":"fuel_switch","name":"Switch to cleaner fuels / biomethane","targets":["Gas","Diesel"],"impact_pct_range":(0.10,0.30),"feasibility_base":0.5,"sdg":[9,12,13]},
    {"id":"behavioral_ops","name":"Operational scheduling & load shifting","targets":["Electricity"],"impact_pct_range":(0.05,0.18),"feasibility_base":0.8,"sdg":[7,13]}
]

INDIVIDUAL_ACTION_TEMPLATES = [
    {"id":"car_reduction","name":"Reduce driving by 25% (carpool, public transport)","target":"Transport","impact_pct":0.25,"feasibility":0.8,"sdg":[11,13]},
    {"id":"ev_switch_small","name":"Switch to hybrid/EV for high-mileage vehicle (partial)","target":"Transport","impact_pct":0.4,"feasibility":0.5,"sdg":[11,13]},
    {"id":"led_switch","name":"Replace lighting with LEDs & smart plugs","target":"Energy","impact_pct":0.12,"feasibility":0.95,"sdg":[7,12]},
    {"id":"reduce_meat","name":"Reduce red-meat meals by 50%","target":"Food","impact_pct":0.30,"feasibility":0.6,"sdg":[12,13]},
    {"id":"buy_less","name":"Reduce new purchases by 30% (repair & reuse)","target":"Lifestyle","impact_pct":0.30,"feasibility":0.7,"sdg":[12]},
    {"id":"insulation","name":"Increase home efficiency (insulation, efficient appliances)","target":"Energy","impact_pct":0.18,"feasibility":0.6,"sdg":[7,13]}
]

def _percent_range_to_value(total_value: float, pct_range: Iterable[float]) -> Tuple[float, float]:
    low = total_value * pct_range[0]
    high = total_value * pct_range[1]
    return float(low), float(high)

def _compute_confidence_for_industry(df: pd.DataFrame) -> float:
    n = len(df)
    base = min(0.9, 0.2 + 0.02 * n)
    return float(min(0.95, base))

def _compute_feasibility_score(base_score: float, complexity: float = 1.0) -> float:
    return float(max(0.0, min(1.0, base_score / complexity)))

def personalized_industry_recommendations(history_df: pd.DataFrame, future_df: pd.DataFrame, anomalies_df: pd.DataFrame, top_n: int = 4) -> List[Dict[str,Any]]:
    recent = history_df.tail(6)
    electricity = float(recent["Electricity_CO2"].sum()) if "Electricity_CO2" in recent.columns else 0.0
    diesel = float(recent["Diesel_CO2"].sum()) if "Diesel_CO2" in recent.columns else 0.0
    gas = float(recent["Gas_CO2"].sum()) if "Gas_CO2" in recent.columns else 0.0
    petrol = float(recent["Petrol_CO2"].sum()) if "Petrol_CO2" in recent.columns else 0.0
    total_recent = max(1e-6, electricity + diesel + gas + petrol)
    shares = {"Electricity": electricity, "Diesel": diesel, "Gas": gas, "Petrol": petrol}
    confidence = _compute_confidence_for_industry(history_df)
    actions = []
    for tpl in INDUSTRY_ACTION_TEMPLATES:
        target_total = sum(shares.get(t, 0.0) for t in tpl["targets"])
        if target_total <= 0:
            continue
        low_saving, high_saving = _percent_range_to_value(target_total, tpl["impact_pct_range"])
        low_pct_total = (low_saving / total_recent) * 100.0
        high_pct_total = (high_saving / total_recent) * 100.0
        feasibility = _compute_feasibility_score(tpl["feasibility_base"])
        if anomalies_df is not None and len(anomalies_df) > 0:
            feasibility *= 0.9
        actions.append({
            "id": tpl["id"],
            "title": tpl["name"],
            "targets": tpl["targets"],
            "estimated_saving_tonnes_low": round(low_saving, 3),
            "estimated_saving_tonnes_high": round(high_saving, 3),
            "estimated_pct_of_recent_total_low": round(low_pct_total, 2),
            "estimated_pct_of_recent_total_high": round(high_pct_total, 2),
            "feasibility_score": round(float(feasibility), 2),
            "confidence": round(confidence, 2),
            "sdg": tpl["sdg"]
        })
    if not actions:
        return [{"type":"Monitor","message":"No major emission sources detected. Collect more data.", "sdg":[12], "confidence": confidence}]
    # try to add anomaly hints
    if anomalies_df is not None and len(anomalies_df) > 0:
        try:
            for _, row in anomalies_df.iterrows():
                d = pd.to_datetime(row["Date"])
                row_hist = history_df[(history_df["Date"].dt.to_period("M") == d.to_period("M"))]
                if len(row_hist) > 0:
                    rowh = row_hist.iloc[0]
                    largest = max([("Electricity_CO2", rowh.get("Electricity_CO2",0)),
                                   ("Diesel_CO2", rowh.get("Diesel_CO2",0)),
                                   ("Gas_CO2", rowh.get("Gas_CO2",0)),
                                   ("Petrol_CO2", rowh.get("Petrol_CO2",0))], key=lambda x: x[1])
                    for a in actions:
                        if largest[0].split("_")[0] in a["targets"]:
                            a.setdefault("hints", []).append({"anomaly_date": d.strftime("%Y-%m-%d"), "likely_driver": largest[0], "value": float(largest[1])})
                            a["confidence"] = round(min(1.0, a["confidence"] + 0.05), 2)
        except Exception:
            pass
    actions_sorted = sorted(actions, key=lambda x: x["estimated_pct_of_recent_total_high"] * x["feasibility_score"], reverse=True)
    return actions_sorted[:top_n]

def personalized_individual_recommendations(individual_result: Dict[str, Any], top_n: int = 4) -> List[Dict[str,Any]]:
    breakdown = individual_result.get("Breakdown_kg", {})
    # normalize keys
    if "Transport_kg" in breakdown:
        transport_kg = float(breakdown.get("Transport_kg", 0.0))
        energy_kg = float(breakdown.get("Energy_kg", 0.0))
        food_kg = float(breakdown.get("Food_kg", 0.0))
        lifestyle_kg = float(breakdown.get("Lifestyle_kg", 0.0))
    else:
        transport_kg = float(breakdown.get("Transport", 0.0))
        energy_kg = float(breakdown.get("Energy", 0.0))
        food_kg = float(breakdown.get("Food", 0.0))
        lifestyle_kg = float(breakdown.get("Lifestyle", 0.0))
    total_kg = max(1e-6, transport_kg + energy_kg + food_kg + lifestyle_kg)
    total_tonnes = total_kg / 1000.0
    actions = []
    for tpl in INDIVIDUAL_ACTION_TEMPLATES:
        target = tpl["target"]
        base = 0.0
        if target == "Transport":
            base = transport_kg
        elif target == "Energy":
            base = energy_kg
        elif target == "Food":
            base = food_kg
        elif target == "Lifestyle":
            base = lifestyle_kg
        else:
            base = total_kg
        est_saving_kg = base * tpl["impact_pct"]
        est_saving_tonnes = est_saving_kg / 1000.0
        est_pct_of_total = (est_saving_tonnes / total_tonnes) * 100.0 if total_tonnes>0 else 0.0
        actions.append({
            "id": tpl["id"],
            "title": tpl["name"],
            "target": target,
            "estimated_saving_tonnes": round(float(est_saving_tonnes), 3),
            "estimated_pct_of_total": round(float(est_pct_of_total), 2),
            "feasibility_score": round(float(tpl["feasibility"]), 2),
            "sdg": tpl["sdg"]
        })
    actions_sorted = sorted(actions, key=lambda x: x["estimated_saving_tonnes"], reverse=True)
    return actions_sorted[:top_n]

# --------------------------
# Unified wrapper callable by backend
# --------------------------
def intelligent_carbon_model(mode: str, data: Any, months_to_predict: int = 6) -> Dict[str, Any]:
    """
    mode: 'individual' -> data: dict (payload)
          'industry' -> data: pandas DataFrame
          'national' -> data ignored (loads OWID)
    Returns dict containing JSON-serializable outputs.
    """
    mode = mode.lower()
    if mode == "individual":
        res = prepare_individual_input(data)
        recs = personalized_individual_recommendations(res)
        res["Recommendations"] = recs
        return res

    if mode == "industry":
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Industry mode expects a pandas DataFrame")
        hist_df = prepare_industry_df(data)
        # try to load pretrained model
        fitted = None
        if os.path.exists(FITTED_MODEL_PATH):
            try:
                fitted = joblib.load(FITTED_MODEL_PATH)
            except Exception:
                fitted = None
        if fitted is None:
            metrics, fitted = train_and_maybe_save(hist_df, test_months=6, save_path=FITTED_MODEL_PATH)
        else:
            metrics = None
        forecast_all, future_df = forecast_with_model(fitted, hist_df, months_to_predict)
        anomalies = detect_anomalies(hist_df)
        recs = personalized_industry_recommendations(hist_df, future_df, anomalies)
        # prepare response
        out = {
            "forecast_all": forecast_all.to_dict(orient="records"),
            "future_forecast": future_df.to_dict(orient="records"),
            "anomalies": anomalies.to_dict(orient="records"),
            "recommendations": recs,
            "metrics": metrics
        }
        return out

    if mode == "national":
        owid = load_owid_data("India")
        if owid is None:
            return {"error": "OWID dataset not found in models folder."}
        try:
            df_yearly = owid.copy()
            df_yearly = df_yearly.sort_values("Date").reset_index(drop=True)
            metrics, fitted = train_and_maybe_save(df_yearly, test_months=2, save_path=None)
            forecast_all, future_df = forecast_with_model(fitted, df_yearly, months_to_predict=6)
            recs = [{"type":"Policy","message":"Accelerate renewable energy and clean transport investments (SDG 7 & 13).","sdg":[7,13]}]
            return {"forecast": future_df.to_dict(orient="records"), "recommendations": recs, "metrics": metrics}
        except Exception as e:
            return {"error": str(e)}

    return {"error": f"Unknown mode '{mode}'."}

# --------------------------
# Utilities: save/load fitted model
# --------------------------
def save_fitted_model(fitted_model: Any, path: Optional[str] = None):
    if path is None:
        path = FITTED_MODEL_PATH
    joblib.dump(fitted_model, path)

def load_fitted_model(path: Optional[str] = None):
    if path is None:
        path = FITTED_MODEL_PATH
    if os.path.exists(path):
        return joblib.load(path)
    return None

# --------------------------
# Demo / quick test when run as script
# --------------------------
if __name__ == "__main__":
    print("=== Carbon Model Demo ===\n")
    # Individual test
    user = {"car_km": 450, "electricity_kwh": 320, "lpg_kg": 6, "meat_meals_per_month": 12, "items_bought_per_month": 2, "waste_recycled_kg": 3}
    print("Individual test input:", user)
    ind = intelligent_carbon_model("individual", user)
    print("\nIndividual output:")
    print("Total_CO2_tonnes:", ind["Total_CO2_tonnes"])
    print("Breakdown_kg:", ind["Breakdown_kg"])
    print("Recommendations (sample):")
    for r in ind["Recommendations"]:
        print("-", r.get("title", r.get("name", "n/a")), "| est_tonnes:", r.get("estimated_saving_tonnes"), "| pct_total:", r.get("estimated_pct_of_total"), "| feasibility:", r.get("feasibility_score"))

    # Industry test with synthetic data
    print("\n---\nIndustry synthetic test (36 months)...")
    df_syn = generate_synthetic_industry(months=36)
    out = intelligent_carbon_model("industry", df_syn, months_to_predict=6)
    print("Forecast (sample rows):", out["future_forecast"][:3])
    print("Anomalies count:", len(out["anomalies"]))
    print("Recommendations (top):")
    for r in out["recommendations"]:
        print("-", r["title"], "| est_low_tonnes:", r.get("estimated_saving_tonnes_low"), "| est_high_tonnes:", r.get("estimated_saving_tonnes_high"), "| pct_high:", r.get("estimated_pct_of_recent_total_high"), "| feas:", r.get("feasibility_score"), "| conf:", r.get("confidence"))
    # National test if OWID exists
    print("\n---\nNational mode test (OWID):")
    ow = load_owid_data("India")
    if ow is None:
        print("OWID file not found at:", OWID_PATH)
    else:
        nat = intelligent_carbon_model("national", None)
        print("National forecast (sample):", nat.get("forecast", [])[:3])
        print("National recs:", nat.get("recommendations"))
