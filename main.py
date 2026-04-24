from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, HnswConfigDiff, Distance, PointStruct
import os
import fitz  # PyMuPDF

import torch
import open_clip
from PIL import Image
from tqdm import tqdm
import uuid
import json

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

import base64

from dotenv import load_dotenv
load_dotenv()

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "research_paper_multimodal-v3"


#Collection
collections = client.get_collections().collections
names = [c.name for c in collections]
VECTOR_SIZE=512# CLIP embedding size

if collection_name not in names:
    client.create_collection(
            collection_name=collection_name,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE
                ),
                hnsw_config=HnswConfigDiff(
                    m=8,              # acc
                    ef_construct=100,   
                )
            )




PDF_PATH = "research_paper3.pdf"
IMAGE_DIR = "extracted_images"
OUTPUT_FILE = "embeddings.json"

CHUNK_SIZE = 400  # characters
CHUNK_OVERLAP = 50

#load clip model
device = "cuda" if torch.cuda.is_available() else "cpu"

model, preprocess, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model = model.to(device)
model.eval()

#Embedding functions
def get_text_embedding(text):
        tokens = tokenizer([text]).to(device)
        with torch.no_grad():
            features = model.encode_text(tokens)
        features /= features.norm(dim=-1, keepdim=True)
        return features[0].cpu().tolist()

def get_image_embedding(image_path):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(image)
    features /= features.norm(dim=-1, keepdim=True)
    return features[0].cpu().tolist()


def generate_embeddings():
        
    os.makedirs(IMAGE_DIR, exist_ok=True)

    def chunk_text(text, size=400, overlap=50):
        chunks = []
        start = 0
        while start < len(text):
            end = start + size
            chunks.append(text[start:end])
            start += size - overlap
        return chunks

    
    doc = fitz.open(PDF_PATH)

    all_embeddings = []

    for page_num in tqdm(range(len(doc)), desc="Processing PDF"):
        page = doc[page_num]

        # text
        text = page.get_text()
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

        for chunk in chunks:
            if chunk.strip():
                emb = get_text_embedding(chunk)

                all_embeddings.append({
                    "id": str(uuid.uuid4()),
                    "type": "text",
                    "page": page_num + 1,
                    "content": chunk,
                    "image_path": None,
                    "embedding": emb
                })

        # img
        image_list = page.get_images(full=True)

        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image["ext"]

            image_filename = f"{IMAGE_DIR}/page{page_num+1}_img{img_index}.{ext}"

            with open(image_filename, "wb") as f:
                f.write(image_bytes)

            try:
                emb = get_image_embedding(image_filename)

                all_embeddings.append({
                    "id": str(uuid.uuid4()),
                    "type": "image",
                    "page": page_num + 1,
                    "content": None,
                    "image_path": image_filename,
                    "embedding": emb
                })
            except Exception as e:
                print(f"Error processing image {image_filename}: {e}")

    #embeddings.json
    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_embeddings, f)

    print(f"\nDone! Saved {len(all_embeddings)} embeddings to {OUTPUT_FILE}")
    return all_embeddings

def insert_data(data):
    
    # Load your embeddings file
    #with open("embeddings.json", "r") as f:
     #   data = json.load(f)
    #data = generate_embeddings()

    points = []

    for item in data:
        point = PointStruct(
            id=item["id"],   # UUID string works fine
            vector=item["embedding"],
            payload={
                "type": item["type"],              # text / image
                "page": item["page"],
                "content": item["content"],
                "image_path": item["image_path"]
            }
        )
        points.append(point)

    client.upsert(collection_name=collection_name,points=points)
    print(len(points))


def image_to_base64(path):
    with open(path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def search(query):
    query_embedding = get_text_embedding(query)  # CLIP text embedding

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=5
    )

    #print(results)
    #for r in results:
     #   print(r.payload)

    context_texts = []
    image_paths = []

    for i, point in enumerate(results.points):
        payload = point.payload
        #print(payload)

        if payload["type"] == "text" and payload["content"]:
            context_texts.append(payload["content"])

        elif payload["type"] == "image" and payload["image_path"]:
            image_paths.append(payload["image_path"])

    context = "\n\n".join(context_texts)

    """
        images = []
        for path in image_paths:
            try:
                img = Image.open(path)
                images.append(img)
            except Exception as e:
                print(f"Error loading image {path}: {e}")
    """
    image_data = []

    for path in image_paths[:2]:
        encoded = image_to_base64(path)
        if encoded:
            image_data.append(encoded)
    
    llm = ChatGoogleGenerativeAI(
        model = "gemini-2.5-flash-lite",
        temperature = 0.3
    )

    prompt = f"""
    You are an expert AI assistant for analyzing research papers.

    Answer the question using ONLY the provided context (text + images).

    Rules:
    - Use both text and images if relevant
    - Do not hallucinate
    - If answer is not found, say: "Answer not found in the document"

    Context:
    {context}

    Question:
    {query}
    """
    #print("Prompt:",prompt)

    response = llm.invoke(
    [
        HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                *[
                    {"type": "image_url", "image_url": img}
                    for img in image_data
                ]
            ]
        )
    ]
)

    print(response.content)

def delete_collection():
    client.delete_collection(collection_name="my_collection")

while True:
    print("\n1. Insert all Data")
    print("2. Search by Query")
    print("3. Delete Collection")
    print("4. Exit")

    choice = input("Enter choice: ")

    if choice == "1":
        data = generate_embeddings()
        insert_data(data)

    elif choice == "2":
        while True:
            query = input("\nEnter query (or 'exit'): ")
            if query.lower() == "exit":
                break
            search(query)

    elif choice == "3":
        delete_collection()

    elif choice == "4":
        break    