# 1. Start from a lightweight official Python image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy and install dependencies first (speeds up future rebuilds via caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the source code and trained model into the container
COPY src/ ./src/
COPY models/ ./models/

# 5. Tell Docker which port FastAPI will listen on
EXPOSE 8000

# 6. Start the FastAPI server accessible from outside the container
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]