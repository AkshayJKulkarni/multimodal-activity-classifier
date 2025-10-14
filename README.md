# Multimodal Activity Classifier

A FastAPI-based multimodal classifier that combines text descriptions and images to predict event categories using DistilBERT and ResNet-18.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare Training Data

Create your training embeddings:

```python
from text_encoder import save_training_embeddings as save_text
from image_encoder import save_training_embeddings as save_image
import joblib

# Your training data
descriptions = ["person walking in park", "cooking dinner", "playing soccer"]
image_paths = ["path/to/walk.jpg", "path/to/cook.jpg", "path/to/soccer.jpg"]
labels = ["outdoor", "indoor", "sports"]

# Generate and save embeddings
save_text(descriptions)
save_image(image_paths)
joblib.dump(labels, 'labels.pkl')
```

### 2. Train Classifier

```bash
python train_classifier.py
```

### 3. Start API

```bash
python app.py
```

API runs at `http://localhost:8000`

## API Endpoints

- **GET `/`** - API status
- **POST `/classify`** - Classify activity
  - Form data: `description` (text) and `image` (file)
  - Returns: `{"predicted_category": "category", "confidence": 0.95}`

## Example Usage

```bash
curl -X POST "http://localhost:8000/classify" \
  -F "description=person running in park" \
  -F "image=@running.jpg"
```

## Architecture

- **Text Encoder**: DistilBERT (768-d embeddings)
- **Image Encoder**: ResNet-18 (512-d embeddings)
- **Classifier**: Logistic Regression on concatenated features (1280-d)
