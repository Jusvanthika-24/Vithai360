# 🌱 Vithai360 – AI Smart Agriculture

**Vithai360** is an AI-powered smart agriculture platform designed to help farmers make informed decisions about crop selection, weather conditions, plant health and agricultural market prices. It combines machine learning with practical farming tools to support smarter and more sustainable agricultural practices.

## 🚀 Features

- **AI Crop Recommendation:** Recommends suitable crops based on soil and agricultural input parameters using a Random Forest machine learning model.
- **Weather Information:** Provides weather information to help farmers make better cultivation decisions.
- **Plant Hygiene Guidance:** Offers information and guidance on maintaining plant health and preventing common agricultural issues.
- **Market Price Information:** Helps farmers access agricultural market price information.
- **Cost Calculator:** Estimates cultivation expenses and potential income to assist farmers in financial planning.
- **Learning Resources:** Provides agricultural learning and guidance for farmers.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development and machine learning |
| FastAPI | Backend API framework |
| HTML | Frontend structure |
| CSS | Styling and UI design |
| JavaScript | Frontend functionality |
| Random Forest | Crop recommendation model |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| OpenWeather API | Weather information |
| AGMARKNET / Data.gov.in | Agricultural market price information |

## 📂 Project Structure

```text
Vithai360/
│
├── Index.html
├── crop_recommendation.html
├── cost_calculator.html
├── learn.html
├── market.html
├── plant_hygiene.html
├── recommend.js
├── style.css
├── logo.jpeg
├── requirements.txt
│
└── backend/
    ├── main.py
    ├── train.py
    ├── datasets/
    ├── models/
    ├── routes/
    └── services/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Jusvanthika-24/Vithai360.git
```

### 2. Navigate to the project directory

```bash
cd Vithai360
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the backend

Navigate to the backend directory:

```bash
cd backend
```

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

### 7. Access the application

Open the frontend `Index.html` file in your browser.

Backend API documentation (when the server is running):

```text
http://127.0.0.1:8000/docs
```

## 🌾 Machine Learning

Vithai360 uses a **Random Forest machine learning algorithm** to recommend suitable crops based on agricultural input data.

The model is trained using a dataset and uses preprocessing techniques to transform input data into a format suitable for prediction.

## 🎯 Project Objective

The objective of Vithai360 is to make agricultural information more accessible through technology, helping farmers make better decisions related to crop selection, plant health, weather and financial planning.

## 🌍 Vision

To support sustainable agriculture by integrating machine learning and digital agricultural resources into a farmer-friendly platform.

---

**Developed as an AI-powered smart agriculture project.**

