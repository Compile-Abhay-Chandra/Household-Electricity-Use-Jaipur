# Local Setup Guide

This guide explains how to set up and run the Household Electricity Use Prediction project on a local machine.

## 1. Prerequisites

Before starting, make sure the following tools are installed:

- Python 3.10 or a compatible Python version
- Git
- Visual Studio Code
- pip (Python package installer)

## 2. Clone the Repository

Clone the project repository using:

```bash
git clone https://github.com/Compile-Abhay-Chandra/Household-Electricity-Use-Jaipur.git
```

Navigate to the project directory:

```bash
cd Household-Electricity-Use-Jaipur
```

## 3. Create a Virtual Environment

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

## 4. Install Dependencies

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

## 5. Run the Prediction API

Start the FastAPI application using:

```bash
python -m uvicorn app.main:app --reload
```

## 6. Access the Application

Once the server starts successfully, open:

- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## 7. Stop the Server

Press `Ctrl + C` in the terminal to stop the application.

**Note:** Retraining may require access to the original datasets managed through DVC. The availability of the prediction API depends on the required model artifact being present.