from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from app.bigram_model import BigramModel
from app.classifier import ImageClassifier
from PIL import Image
import spacy
import io

app = FastAPI()

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

# Initialize Bigram Model
bigram_model = BigramModel(corpus)

# Load spaCy word embedding model
nlp = spacy.load("en_core_web_lg")

# The image classifier is loaded when it is first used
image_classifier = None


class TextGenerationRequest(BaseModel):
    start_word: str
    length: int


class EmbeddingRequest(BaseModel):
    word: str


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(
        request.start_word,
        request.length
    )
    return {"generated_text": generated_text}


@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    word = nlp(request.word)
    embedding = word.vector.tolist()

    return {
        "word": request.word,
        "embedding": embedding
    }


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    global image_classifier

    # Read the uploaded image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    # Load the trained model once
    if image_classifier is None:
        image_classifier = ImageClassifier()

    predicted_class = image_classifier.predict(image)

    return {"class": predicted_class}
