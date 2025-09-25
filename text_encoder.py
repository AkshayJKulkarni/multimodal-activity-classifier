import numpy as np
import joblib
from transformers import DistilBertTokenizer, DistilBertModel
import torch

# Initialize model and tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertModel.from_pretrained('distilbert-base-uncased')
model.eval()

def get_text_embedding(text: str) -> np.array:
    """Encode text into embeddings using DistilBERT."""
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
        # Use [CLS] token embedding
        embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    
    return embedding

def save_training_embeddings(descriptions, filepath='text_embeddings.pkl'):
    """Save embeddings for all training descriptions."""
    embeddings = [get_text_embedding(desc) for desc in descriptions]
    joblib.dump(embeddings, filepath)
    return embeddings