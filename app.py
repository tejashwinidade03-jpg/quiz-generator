from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import io
import torch

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load CLIP model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


@app.get("/")
def home():
    return {"message": "Zero-Shot Image Classification API Running"}


@app.post("/classify")
async def classify_image(
    image: UploadFile = File(...),
    labels: str = Form(...)
):
    contents = await image.read()

    img = Image.open(io.BytesIO(contents)).convert("RGB")

    label_list = [label.strip() for label in labels.split(",")]

    inputs = processor(
        text=label_list,
        images=img,
        return_tensors="pt",
        padding=True
    )

    outputs = model(**inputs)

    probs = outputs.logits_per_image.softmax(dim=1)

    idx = probs.argmax().item()

    prediction = label_list[idx]
    confidence = round(
        probs[0][idx].item() * 100,
        2
    )

    return {
        "prediction": prediction,
        "confidence": confidence
    }