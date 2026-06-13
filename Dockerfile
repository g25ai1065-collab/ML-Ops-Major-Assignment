# 1. Use an official lightweight Python base image
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy dependencies and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy your project files into the container
COPY . .

# 5. Expose the port your Flask app runs on
EXPOSE 5000

# 6. Command to start your application
CMD ["python", "app.py"]