from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import pickle
import os
import numpy as np
import pandas as pd
from datetime import datetime
import requests

# ================= APP =================
app = FastAPI(title="🌾 Vithai360 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "datasets/crop_data.csv")

# ================= DATA =================
df = pd.read_csv(DATA_PATH)

df["soil"] = df["soil"].str.lower().str.strip()
df["location"] = df["location"].str.lower().str.strip()
df["crop"] = df["crop"].str.lower().str.strip()

print("✅ Dataset Loaded:", len(df))


# ================= MODEL LOAD =================

model = None
soil_enc = None
season_enc = None
location_enc = None
crop_enc = None

print("📂 MODEL DIR:", MODEL_DIR)

try:

    print("📁 Files Found:")
    print(os.listdir(MODEL_DIR))

    model = pickle.load(
        open(os.path.join(MODEL_DIR, "model.pkl"), "rb")
    )

    soil_enc = pickle.load(
        open(os.path.join(MODEL_DIR, "soil_encoder.pkl"), "rb")
    )

    season_enc = pickle.load(
        open(os.path.join(MODEL_DIR, "season_encoder.pkl"), "rb")
    )

    location_enc = pickle.load(
        open(os.path.join(MODEL_DIR, "location_encoder.pkl"), "rb")
    )

    crop_enc = pickle.load(
        open(os.path.join(MODEL_DIR, "crop_encoder.pkl"), "rb")
    )

    print("✅ Model Loaded Successfully")

    print("📊 Model Features:")
    print(model.feature_names_in_)

except Exception as e:

    print("❌ Model Error:", str(e))

    model = None
    soil_enc = None
    season_enc = None
    location_enc = None
    crop_enc = None
# ================= INPUT =================
class RecommendInput(BaseModel):
    soil: str
    location: str

# ================= KEYS =================
WEATHER_API = "c39f5f17162c4baf866d39cd95be2ffc"
AGRI_API_KEY = "579b464db66ec23bdd0000014441664174d548b8613b36f75efe66e0"

# ================= WEATHER =================
def get_weather(location):
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"

        res = requests.get(url, params={
            "q": f"{location},Tamil Nadu,IN",
            "appid": WEATHER_API,
            "units": "metric"
        }, timeout=5)
        print("🌦 API Response:", res.text)
        if res.status_code != 200:
            print("❌ Weather API error:", res.text)
            raise Exception("Invalid location")

        data = res.json()

        return {
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "condition": data["weather"][0]["description"]
        }

    except Exception as e:
        print("❌ Weather fallback:", e)

        return {
            "temperature": 30,
            "humidity": 60,
            "condition": "Unavailable"   # 🔥 better than 'unknown'
        }
# ================= SEASON =================
def get_season():
    m = datetime.now().month
    if m in [3,4,5]:
        return "summer"
    elif m in [6,7,8]:
        return "spring"
    elif m in [9,10,11]:
        return "autumn"
    else:
        return "winter"

# ================= AGRI ADVICE =================
def get_agri_advice(crop):

    try:

        row = df[
            df["crop"].astype(str).str.lower().str.strip()
            == crop.lower().strip()
        ]

        if row.empty:
            return {
                "irrigation": "Not Available",
                "fertilizer": "Not Available",
                "pesticide": "General monitoring recommended",
                "duration": "Not Available"
            }

        row = row.iloc[0]

        irrigation = str(row.get("Irrigation", "Not Available"))
        fertilizer = str(row.get("Fertilizer", "Not Available"))

        duration = str(
            row.get(
                "Cultivation_Duration_Days",
                "Not Available"
            )
        )

        return {
            "irrigation": irrigation,
            "fertilizer": fertilizer,
            "pesticide": "Monitor pests regularly",
            "duration": duration + " days"
        }

    except Exception as e:

        print("❌ Advice Error:", e)

        return {
            "irrigation": "Not Available",
            "fertilizer": "Not Available",
            "pesticide": "Not Available",
            "duration": "Not Available"
        }
# ================= ROOT =================
@app.get("/")
def home():
    return {"message": "🌾 Vithai360 API Running"}

# ================= RECOMMEND =================
@app.post("/recommend")
def recommend(data: RecommendInput):

    if model is None:
        return {"error": "Model not loaded"}

    try:

        soil = data.soil.lower().strip()
        location = data.location.lower().strip()

        # Weather
        weather = get_weather(location)

        # Season
        season = get_season()

        # Encode inputs
        soil_val = (
            soil_enc.transform([soil])[0]
            if soil in soil_enc.classes_
            else 0
        )

        season_val = (
            season_enc.transform([season])[0]
            if season in season_enc.classes_
            else 0
        )

        location_val = (
            location_enc.transform([location])[0]
            if location in location_enc.classes_
            else 0
        )

        # Create feature dataframe
        features = pd.DataFrame([{
            "soil": soil_val,
            "season": season_val,
            "location": location_val
        }])

        # Predict crop
        pred = model.predict(features)[0]

        crop = crop_enc.inverse_transform([pred])[0]

        # Get advice from dataset
        advice = get_agri_advice(crop)

        return {

            "soil": soil,
            "location": location,
            "season": season,

            "weather": {
                "temperature": weather.get("temperature"),
                "humidity": weather.get("humidity"),
                "condition": weather.get("condition")
            },

            "recommended_crop": crop,

            "advice": {
                "irrigation": advice.get("irrigation"),
                "fertilizer": advice.get("fertilizer"),
                "pesticide": advice.get("pesticide"),
                "duration": advice.get("duration")
            }
        }

    except Exception as e:

        print("❌ Recommend Error:", e)

        return {
            "error": str(e)
        }

# =========================================================
# MARKET FALLBACK DATASET LOAD
# =========================================================

MARKET_DATA_PATH = os.path.join(
    BASE_DIR,
    "datasets",
    "indian_crop_market_prices.csv"
)

print("📂 Market CSV Path:", MARKET_DATA_PATH)

try:

    market_df = pd.read_csv(MARKET_DATA_PATH)

    # Clean column names
    market_df.columns = (
        market_df.columns
        .str.strip()
        .str.lower()
    )

    print(
        "📋 Market CSV Columns:",
        market_df.columns.tolist()
    )

    # Clean crop names
    market_df["crop"] = (
        market_df["crop"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Convert price:
    # ₹4,625 -> 4625
    # ₹3,05,000 -> 305000
    market_df["price_numeric"] = (
        market_df["price"]
        .astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    market_df["price_numeric"] = pd.to_numeric(
        market_df["price_numeric"],
        errors="coerce"
    )

    print(
        "✅ Market fallback dataset loaded:",
        len(market_df)
    )

except Exception as e:

    print(
        "❌ Market fallback dataset loading error:",
        e
    )

    # Prevent NameError
    market_df = pd.DataFrame(
        columns=[
            "crop",
            "market",
            "price",
            "source",
            "price_numeric"
        ]
    )


# =========================================================
# MARKET INFORMATION API
# =========================================================

@app.get("/market/{crop}")
def market(crop: str):

    crop = crop.strip().lower()

    url = (
        "https://api.data.gov.in/resource/"
        "35985678-0d79-46b4-9ed6-6f13308a1d24"
    )

    # =====================================================
    # USER INPUT -> AGMARKNET COMMODITY NAME
    # =====================================================

    crop_map = {

        # Cereals
        "rice": "Paddy(Dhan)(Common)",
        "paddy": "Paddy(Dhan)(Common)",
        "wheat": "Wheat",
        "maize": "Maize",
        "corn": "Maize",
        "barley": "Barley",
        "ragi": "Ragi (Finger Millet)",
        "bajra": "Bajra(Pearl Millet/Cumbu)",
        "jowar": "Jowar(Sorghum)",
        "sorghum": "Jowar(Sorghum)",

        # Pulses
        "green gram":
            "Green Gram (Moong)(Whole)",

        "moong":
            "Green Gram (Moong)(Whole)",

        "black gram":
            "Black Gram (Urd Beans)(Whole)",

        "urad":
            "Black Gram (Urd Beans)(Whole)",

        "red gram":
            "Arhar (Tur/Red Gram)(Whole)",

        "tur dal":
            "Arhar (Tur/Red Gram)(Whole)",

        "bengal gram":
            "Bengal Gram(Gram)(Whole)",

        "chickpea":
            "Bengal Gram(Gram)(Whole)",

        "gram":
            "Bengal Gram(Gram)(Whole)",

        # Commercial / Oil crops
        "groundnut": "Groundnut",
        "cotton": "Cotton",
        "sugarcane": "Sugarcane",

        "soybean": "Soyabean",
        "soyabean": "Soyabean",

        "mustard": "Mustard",

        "sesame":
            "Sesamum(Sesame,Gingelly,Til)",

        "gingelly":
            "Sesamum(Sesame,Gingelly,Til)",

        "sunflower": "Sunflower",
        "coconut": "Coconut",

        # Spices
        "chilli": "Chillies(Dry)",
        "dry chilli": "Chillies(Dry)",
        "chillies": "Chillies(Dry)",

        "turmeric": "Turmeric",
        "ginger": "Ginger(Dry)",
        "garlic": "Garlic",

        "coriander seed":
            "Coriander(Leaves)",

        "jeera":
            "Cummin Seed(Jeera)",

        "fenugreek":
            "Methi Seeds",

        "black pepper":
            "Black Pepper",

        # Vegetables
        "onion": "Onion",
        "tomato": "Tomato",
        "potato": "Potato",
        "cabbage": "Cabbage",
        "cauliflower": "Cauliflower",
        "brinjal": "Brinjal",

        "okra":
            "Bhindi(Ladies Finger)",

        "ladies finger":
            "Bhindi(Ladies Finger)",

        "carrot": "Carrot",
        "beetroot": "Beetroot",
        "radish": "Raddish",
        "pumpkin": "Pumpkin",

        "cucumber":
            "Cucumbar(Kheera)",

        "bottle gourd":
            "Bottle Gourd",

        "bitter gourd":
            "Bitter Gourd",

        "ridge gourd":
            "Ridgeguard(Tori)",

        "snake gourd":
            "Snakeguard",

        "green chilli":
            "Green Chilli",

        "french beans":
            "French Beans (Frasbean)",

        "cluster beans":
            "Cluster beans",

        "green peas":
            "Peas Wet",

        "drumstick":
            "Drumstick",

        "capsicum":
            "Capsicum",

        "sweet potato":
            "Sweet Potato",

        "tapioca":
            "Tapioca",

        "yam":
            "Elephant Yam (Suran)",

        # Fruits
        "banana": "Banana",
        "green banana": "Banana - Green",

        "mango": "Mango",
        "papaya": "Papaya",
        "guava": "Guava",
        "grapes": "Grapes",
        "apple": "Apple",
        "orange": "Orange",

        "sweet lime":
            "Mousambi(Sweet Lime)",

        "pomegranate":
            "Pomegranate",

        "watermelon":
            "Water Melon",

        "muskmelon":
            "Karbuja(Musk Melon)",

        "pineapple":
            "Pineapple",

        "sapota":
            "Chikoos(Sapota)",

        "jackfruit":
            "Jack Fruit",

        "lemon":
            "Lemon",

        "amla":
            "Amla(Nelli Kai)",

        # Other
        "tamarind":
            "Tamarind Fruit",

        "curry leaves":
            "Curry Leaf",

        "mint":
            "Mint(Pudina)",

        "coriander leaves":
            "Coriander(Leaves)",

        "spinach":
            "Spinach",

        "methi leaves":
            "Methi(Leaves)"
    }

    api_crop = crop_map.get(
        crop,
        crop.title()
    )


    # =====================================================
    # FALLBACK CSV FUNCTION
    # =====================================================

    def get_fallback_price(reason):

        try:

            print(
                "📂 Searching fallback CSV for:",
                crop
            )

            row = market_df[
                market_df["crop"] == crop
            ]

            # Handle common aliases
            fallback_aliases = {

                "corn":
                    "maize",

                "jowar":
                    "sorghum",

                "okra":
                    "ladies finger",

                "chilli":
                    "dry chilli",

                "chillies":
                    "dry chilli",

                "cumin":
                    "jeera"
            }

            if row.empty and crop in fallback_aliases:

                fallback_crop = (
                    fallback_aliases[crop]
                )

                row = market_df[
                    market_df["crop"]
                    == fallback_crop
                ]

            # Crop not present
            if row.empty:

                print(
                    "❌ Crop not found in fallback CSV:",
                    crop
                )

                return {
                    "crop": crop.title(),

                    "market": "N/A",

                    "price": None,

                    "source":
                        "No market data available",

                    "available": False,

                    "live_data": False,

                    "data_type":
                        "unavailable",

                    "message":
                        "Market price not available for this crop.",

                    "fallback_reason":
                        reason
                }

            row = row.iloc[0]

            price = row[
                "price_numeric"
            ]

            if pd.isna(price):

                print(
                    "❌ Invalid CSV price:",
                    crop
                )

                return {
                    "crop": crop.title(),

                    "market":
                        "Agmarknet API",

                    "price": None,

                    "source":
                        "Live API",

                    "available": False,

                    "live_data": False,

                    "data_type":
                        "unavailable",

                    "message":
                        "Fallback price is invalid."
                }

            price = float(price)

            print(
                "✅ Fallback price found:",
                price
            )

            return {

                "crop":
                    str(
                        row["crop"]
                    ).title(),

                "market":
                    "Agmarknet API",

                "price":
                    price,

                "source":
                    "Live API",

                "available":
                    True,

                "live_data":
                    False,

                "data_type":
                    "fallback",

                "fallback_reason":
                    reason
            }

        except Exception as e:

            print(
                "❌ Fallback function error:",
                e
            )

            return {

                "crop":
                    crop.title(),

                "market":
                    "N/A",

                "price":
                    None,

                "source":
                    "Fallback Error",

                "available":
                    False,

                "live_data":
                    False,

                "data_type":
                    "error"
            }


    # =====================================================
    # TRY LIVE AGMARKNET API
    # =====================================================

    try:

        print(
            "\n================================"
        )

        print(
            "       MARKET INFORMATION"
        )

        print(
            "================================"
        )

        print(
            "🌾 User crop:",
            crop
        )

        print(
            "🔍 API crop:",
            api_crop
        )

        params = {

            "api-key":
                AGRI_API_KEY,

            "format":
                "json",

            "filters[State]":
                "Tamil Nadu",

            "filters[Commodity]":
                api_crop,

            "limit":
                5
        }

        # =================================================
        # CALL LIVE API
        # =================================================

        response = requests.get(
            url,
            params=params,
            timeout=(5, 15)
        )

        print(
            "📡 API status:",
            response.status_code
        )

        response.raise_for_status()

        data = response.json()

        records = data.get(
            "records",
            []
        )

        print(
            "📊 Live records:",
            len(records)
        )


        # =================================================
        # NO LIVE DATA
        # =================================================

        if not records:

            print(
                "⚠ No live records."
            )

            print(
                "📂 Switching to fallback CSV."
            )

            return get_fallback_price(
                "No live AGMARKNET records found."
            )


        # =================================================
        # EXTRACT VALID PRICE RECORDS
        # =================================================

        valid_records = []

        for item in records:

            try:

                raw_price = str(
                    item.get(
                        "Modal_Price",
                        "0"
                    )
                )

                raw_price = (
                    raw_price
                    .replace(",", "")
                    .strip()
                )

                modal_price = float(
                    raw_price
                )

                if modal_price <= 0:
                    continue

                valid_records.append({

                    "price":
                        modal_price,

                    "market":
                        item.get(
                            "Market",
                            "AGMARKNET"
                        ),

                    "date":
                        item.get(
                            "Arrival_Date",
                            ""
                        )
                })

            except (
                ValueError,
                TypeError
            ):

                continue


        # =================================================
        # LIVE RECORDS BUT NO VALID PRICE
        # =================================================

        if not valid_records:

            print(
                "⚠ No valid live prices."
            )

            print(
                "📂 Switching to fallback CSV."
            )

            return get_fallback_price(
                "No valid live market price found."
            )


        # =================================================
        # SORT BY DATE
        # =================================================

        def parse_date(item):

            try:

                return datetime.strptime(
                    item["date"],
                    "%d/%m/%Y"
                )

            except (
                ValueError,
                TypeError
            ):

                return datetime.min


        valid_records.sort(
            key=parse_date,
            reverse=True
        )


        latest = valid_records[0]

        latest_price = latest[
            "price"
        ]

        latest_market = latest[
            "market"
        ]

        latest_date = latest[
            "date"
        ]


        print(
            "✅ Live price:",
            latest_price
        )

        print(
            "🏪 Market:",
            latest_market
        )

        print(
            "📅 Date:",
            latest_date
        )


        # =================================================
        # LIVE RESPONSE
        # =================================================

        return {

            "crop":
                crop.title(),

            "market":
                latest_market,

            "price":
                latest_price,

            "date":
                latest_date,

            "source":
                "Live AGMARKNET API",

            "available":
                True,

            "live_data":
                True,

            "data_type":
                "live"
        }


    # =====================================================
    # TIMEOUT -> CSV
    # =====================================================

    except requests.exceptions.Timeout:

        print(
            "⚠ AGMARKNET API timed out."
        )

        print(
            "📂 Switching to fallback CSV."
        )

        return get_fallback_price(
            "AGMARKNET API timed out."
        )


    # =====================================================
    # CONNECTION ERROR -> CSV
    # =====================================================

    except requests.exceptions.ConnectionError:

        print(
            "⚠ Unable to connect to AGMARKNET."
        )

        print(
            "📂 Switching to fallback CSV."
        )

        return get_fallback_price(
            "Unable to connect to AGMARKNET API."
        )


    # =====================================================
    # REQUEST / HTTP ERROR -> CSV
    # =====================================================

    except requests.exceptions.RequestException as e:

        print(
            "⚠ AGMARKNET request error:",
            e
        )

        print(
            "📂 Switching to fallback CSV."
        )

        return get_fallback_price(
            "AGMARKNET API request failed."
        )


    # =====================================================
    # OTHER ERROR -> CSV
    # =====================================================

    except Exception as e:

        print(
            "❌ Market processing error:",
            e
        )

        print(
            "📂 Switching to fallback CSV."
        )

        return get_fallback_price(
            "Unable to process live market data."
        )
# ================= HYGIENE =================
@app.post("/hygiene-check")
def hygiene_check(data: dict):

    try:
        crop = data.get("crop", "").lower()
        answers = data.get("answers", [])

        if not answers or len(answers) != 5:
            return {"error": "Invalid answers"}

        # ✅ Score calculation
        score = answers.count("yes") * 20

        # ✅ Level
        if score >= 80:
            level = "Excellent"
        elif score >= 60:
            level = "Good"
        elif score >= 40:
            level = "Moderate"
        else:
            level = "Poor"

        # ✅ Suggestions (SMART PART 🔥)
        suggestions = []

        if answers[0] == "no":
            suggestions.append("Remove infected plants immediately")

        if answers[1] == "no":
            suggestions.append("Clean and disinfect tools regularly")

        if answers[2] == "no":
            suggestions.append("Use certified quality seeds")

        if answers[3] == "no":
            suggestions.append("Inspect crops weekly for pests")

        if answers[4] == "no":
            suggestions.append("Avoid stagnant water in field")

        # fallback
        if not suggestions:
            suggestions.append("Great job! Maintain current practices 👍")

        return {
            "crop": crop,
            "score": score,
            "level": level,
            "suggestions": suggestions
        }

    except Exception as e:
        return {"error": str(e)}

# ================= COST =================
yield_data = {
    "rice": 2500,
    "wheat": 2000,
    "maize": 2200,
    "tomato": 2000,
    "banana": 4000
}

@app.post("/cost-predict")
def cost_predict(data: dict):

    crop = data.get("crop", "").lower()
    area = float(data.get("area", 0))
    cost = float(data.get("cost", 0))

    base_yield = yield_data.get(crop, 2000)

    price = 10  # fallback safe price

    total_yield = base_yield * area
    income = total_yield * price
    profit = income - cost

    return {
        "crop": crop,
        "yield": total_yield,
        "price": price,   # ✅ FIX ADDED
        "income": income,
        "profit": profit
    }