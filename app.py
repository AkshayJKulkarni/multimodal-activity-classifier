from fastapi import FastAPI, HTTPException, UploadFile, File, Form
import numpy as np
import joblib
from io import BytesIO
from PIL import Image
from text_encoder import get_text_embedding
from image_encoder import get_image_embedding
import tempfile
import os

app = FastAPI()

# Load trained classifier
classifier = joblib.load('multimodal_classifier.pkl')

@app.get("/")
def root():
    return {"message": "Multimodal Activity Classifier API"}

@app.post("/classify")
async def classify(description: str = Form(...), image: UploadFile = File(...)):
    try:
        # Validate inputs
        if not description.strip():
            raise HTTPException(status_code=400, detail="Description cannot be empty")
        
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Get text embedding
        text_embedding = get_text_embedding(description)
        
        # Save uploaded image temporarily and get embedding
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            content = await image.read()
            tmp_file.write(content)
            tmp_file.flush()
            
            image_embedding = get_image_embedding(tmp_file.name)
            os.unlink(tmp_file.name)
        
        # Concatenate embeddings
        multimodal_features = np.hstack([text_embedding, image_embedding]).reshape(1, -1)
        
        # Predict category
        prediction = classifier.predict(multimodal_features)[0]
        confidence = classifier.predict_proba(multimodal_features).max()
        
        return {
            "predicted_category": prediction,
            "confidence": float(confidence)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)