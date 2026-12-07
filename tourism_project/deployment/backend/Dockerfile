# Backend: Flask API served by gunicorn
FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app.py + best_tourism_model_v1.joblib + model_config.json
COPY . .

EXPOSE 7860
# 'app:tourism_api' = file app.py, Flask object tourism_api
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:7860", "--timeout", "120", "app:tourism_api"]
