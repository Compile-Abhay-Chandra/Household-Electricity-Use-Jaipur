# API Usage Guide

This document explains how to interact with the Household Electricity Use Prediction API.

## 1. Starting the API

Run the following command from the project root directory:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## 2. Available Endpoints

### Health Check

**Method:** GET

**Endpoint:** `/health`

This endpoint checks whether the API is running.

Open the following URL in your browser:

```text
http://127.0.0.1:8000/health
```

### Electricity Consumption Prediction

**Method:** POST

**Endpoint:** `/predict`

This endpoint accepts household information and returns a predicted electricity consumption value in kWh.

## 3. API Documentation

FastAPI provides interactive API documentation through Swagger UI.

Open:

```text
http://127.0.0.1:8000/docs
```

From this page, users can view available endpoints, enter request data, and test API operations.

## 4. Example Prediction Input

The prediction request uses household-related features such as:

- `rooms`
- `members`
- `ac_hours_per_day`
- `avg_temp_c`
- `house_area_sqft`
- `solar_kw`
- `connection`
- `feeder`

The exact accepted values and required fields are defined by the application's request schema.

## 5. Prediction Output

A successful prediction returns the estimated household electricity consumption in kWh.

The API uses the trained machine learning model to generate the prediction.

## 6. Error Handling

If the API encounters invalid input or an internal error, it returns an appropriate HTTP error response.

Always check the API documentation for the exact request schema before submitting a prediction.