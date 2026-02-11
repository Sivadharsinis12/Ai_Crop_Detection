from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import base64
from PIL import Image
import io

app = FastAPI()
from datetime import datetime

history_data = []

# ✅ CORS (Frontend connection)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all frontends
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "AI Crop Disease Detection API Running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read the uploaded file
    file_content = await file.read()
    # Open image with PIL and resize to 224x224
    image = Image.open(io.BytesIO(file_content))
    image = image.resize((224, 224))
    # Save resized image to bytes
    buffer = io.BytesIO()
    image.save(buffer, format=image.format or 'JPEG')
    resized_content = buffer.getvalue()
    # Encode as base64
    image_base64 = base64.b64encode(resized_content).decode('utf-8')
    image_url = f"data:{file.content_type};base64,{image_base64}"

    result = {
        "disease": "Leaf Blight",
        "crop": "Tomato",
        "confidence": 87,
        "date": datetime.now().strftime("%d %b %Y %H:%M"),
        "image_url": image_url
    }
    history_data.append(result)

    return {
        "disease": result["disease"],
        "confidence": result["confidence"],
        "cause": "Fungal infection",
        "description": "A fungal disease affecting crop leaves.",
        "prevention": "Avoid overhead irrigation.",
        "medicine": "Use Mancozeb",
        "image_url": image_url
    }

@app.get("/history")
def history():
    return history_data

@app.delete("/delete/{index}")
def delete_history(index: int):
    if 0 <= index < len(history_data):
        del history_data[index]
        return {"message": "History item deleted"}
    return {"error": "Invalid index"}, 400

