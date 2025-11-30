
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np

# Load models
print("Loading models, please wait...")
sentiment_model = pipeline("sentiment-analysis")
intent_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

#  possible intents
INTENTS = ["greeting", "complaint", "question", "request", "propose"]

# Function  sentiment
def get_sentiment(text):
    result = sentiment_model(text)[0]
    return result['label'], result['score']

# Function  intent
def get_intent(text):
    result = intent_model(text, INTENTS)
    return result['labels'][0], result['scores'][0]

# Function  semantic embeddings
def get_semantic_vector(text):
    return embedder.encode(text)

# Function  final score
def compute_score(text):
    sentiment_label, sentiment_score = get_sentiment(text)
    intent_label, intent_score = get_intent(text)
    semantic_vector = get_semantic_vector(text)
    semantic_strength = float(np.linalg.norm(semantic_vector))  # magnitude of embedding

   
    final_score = (intent_score * 0.4) + (sentiment_score * 0.3) + (semantic_strength * 0.3)

    return {
        "query": text,
        "sentiment": sentiment_label,
        "sentiment_score": float(sentiment_score),
        "intent": intent_label,
        "intent_score": float(intent_score),
        "semantic_strength": semantic_strength,
        "final_score": final_score
    }

#  run
if __name__ == "__main__":
    while True:
        query = input("Enter your query (or 'exit' to quit): ")
        if query.lower() == "exit":
            break
        result = compute_score(query)
        print(result)
