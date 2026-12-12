FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY models/ models/
EXPOSE 8000
# JSON API; Streamlit app: streamlit run app/streamlit_app.py --server.port 8501
CMD ["python", "-m", "src.api"]
