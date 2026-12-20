import io
import pickle
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile

app = FastAPI()

# Load your pickled CNN model once at startup
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/")
def home():
    return {"status": "CNN API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1. Read and resize image to match your CNN's training input (e.g., 224x224)
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
    
    # 2. Convert to array/tensor (adjust normalization to match your training code)
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    
    # Note: If using PyTorch, transpose to (1, 3, 224, 224) and convert to torch.tensor:
    # import torch
    # tensor = torch.tensor(img_array).permute(0, 3, 1, 2)
    # with torch.no_grad():
    #     prediction = model(tensor).numpy().tolist()

    prediction = model.predict(img_array).tolist()
    return {"prediction": prediction}
