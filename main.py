from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel
from app.bigram_model import BigramModel
from app.classifier import ImageClassifier
from app.gan_trainer import DigitGenerator
from app.diffusion_trainer import DiffusionGenerator
from app.energy_trainer import EnergyGenerator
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
digit_generator = None
diffusion_generator = None
energy_generator = None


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
    generated_text = bigram_model.generate_text(request.start_word, request.length)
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


@app.get(
    "/generate-digit",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}}
)
def generate_digit(seed: int | None = Query(default=None, ge=0, le=2**32 - 1)):
    global digit_generator

    # Load the trained generator once
    if digit_generator is None:
        try:
            digit_generator = DigitGenerator()
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Train the GAN first: python -m app.gan_trainer"
            )

    image = digit_generator.generate(seed)
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")

    return Response(content=image_bytes.getvalue(), media_type="image/png")


def png_response(image):
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    return Response(content=image_bytes.getvalue(), media_type="image/png")


@app.get(
    "/generate-diffusion",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
    summary="Generate a CIFAR-10 image with the diffusion model",
)
def generate_diffusion(seed: int | None = Query(default=None, ge=0, le=2**32 - 1)):
    global diffusion_generator
    if diffusion_generator is None:
        try:
            diffusion_generator = DiffusionGenerator()
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Train the diffusion model first: python -m app.diffusion_trainer",
            ) from None
    return png_response(diffusion_generator.generate(seed))


@app.get(
    "/generate-energy",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
    summary="Generate a CIFAR-10 image with the energy-based model",
)
def generate_energy(
    seed: int | None = Query(default=None, ge=0, le=2**32 - 1),
    steps: int | None = Query(default=None, ge=1, le=1000),
):
    global energy_generator
    if energy_generator is None:
        try:
            energy_generator = EnergyGenerator()
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Train the energy model first: python -m app.energy_trainer",
            ) from None
    return png_response(energy_generator.generate(seed, steps))
