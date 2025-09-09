import base64
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import io
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import logging
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
import os
import openai
from dotenv import load_dotenv
load_dotenv()
# Setup OpenAI
openai.api_key = load_dotenv("OPENAI_API_KEY")
# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Waste Classifier (PyTorch)")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# 1) Class list (must match training)
# -------------------------
CLASSES = [
    'aerosol_cans','aluminum_food_cans','aluminum_soda_cans','cardboard_boxes','cardboard_packaging',
    'clothing','coffee_grounds','disposable_plastic_cutlery','eggshells','food_waste',
    'glass_beverage_bottles','glass_cosmetic_containers','glass_food_jars','magazines','newspaper',
    'office_paper','paper_cups','plastic_cup_lids','plastic_detergent_bottles','plastic_food_containers',
    'plastic_shopping_bags','plastic_soda_bottles','plastic_straws','plastic_trash_bags','plastic_water_bottles',
    'shoes','steel_food_cans','styrofoam_cups','styrofoam_food_containers','tea_bags'
]
NUM_CLASSES = len(CLASSES)

# -------------------------
# 2) Configuration
# -------------------------
CONFIDENCE_THRESHOLD = 0.6  # You might want to lower this initially
MODEL_PATH = "waste_classifier_cnn.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")

# -------------------------
# 3) DTO response
# -------------------------
class ClassificationResponse(BaseModel):
    label: str
    confidence: float
    ros_command: str
    classified_at: datetime

# -------------------------
# 4) Preprocessing (MUST MATCH YOUR COLAB test_transform!)
# -------------------------
preprocess = transforms.Compose([
    transforms.Resize((128, 128)),  # Same as your test_transform
    transforms.ToTensor()           # Same as your test_transform
    # NO NORMALIZATION - your model wasn't trained with it!
])

# -------------------------
# 5) Load model
# -------------------------
try:
    model = models.resnet18(pretrained=False)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
    
except FileNotFoundError:
    logger.error(f"Model file not found: {MODEL_PATH}")
    raise RuntimeError(f"Model file not found: {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")
    raise RuntimeError(f"Failed to load model: {str(e)}")
# -------------------------
# RAG Setup (OpenAI Embeddings)
# -------------------------
try:
    # Initialize Qdrant (in-memory for development)
    qdrant_client = QdrantClient(location=":memory:")
    
    # Create vector store
    vector_store = QdrantVectorStore(client=qdrant_client, collection_name="waste_playbook")
    
    # Load documents
    documents = SimpleDirectoryReader(input_files=["robotic_playbook.md"]).load_data()
    embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    # Create index with OpenAI embeddings (it will use the API key you set)
    vector_index = VectorStoreIndex.from_documents(
        documents, 
        vector_store=vector_store,
        embed_model=embed_model  # Specify OpenAI embedding model
    )
    
    # Create query engine
    global query_engine
    query_engine = vector_index.as_query_engine(
        similarity_top_k=2,
        llm=OpenAI(model="gpt-4o-mini")  # Add this for better responses
    )
    
    logger.info("RAG system initialized successfully with OpenAI embeddings")
    
except Exception as e:
    logger.error(f"Failed to initialize RAG system: {str(e)}")
    # Don't crash the app if RAG fails, we can still use basic commands
    query_engine = None

# -------------------------
# 6) Helper functions (UPDATED)
# -------------------------
def generate_smart_ros_command(label: str, confidence: float) -> str:
    """
    Generates ROS command using RAG for intelligent decision making
    Falls back to basic command if RAG is unavailable
    """
    # Fallback if RAG isn't working
    if query_engine is None:
        return build_basic_ros_command(label)
    
    try:
        # Query our robotic playbook for specific instructions
        response = query_engine.query(
            f"Generate a precise ROS command sequence for picking up a {label} with {confidence:.2f} confidence. "
            f"Include specific parameters like gripper force, approach angle, and movement velocity. "
            f"Return only the ROS command string ready to be executed."
        )
        
        if response and str(response).strip():
            logger.info(f"RAG generated command: {response}")
            return str(response).strip()
        else:
            # Fallback if RAG doesn't return good results
            return build_basic_ros_command(label)
            
    except Exception as e:
        logger.warning(f"RAG query failed: {str(e)}, using fallback command")
        return build_basic_ros_command(label)
    
def build_basic_ros_command(label: str) -> str:
    """Fallback function that maintains your original logic"""
    if label == "unknown":
        return "move_to_unknown_bin"
    
    category_map = {
        # Plastic items
        "plastic_soda_bottles": "plastic",
        "plastic_water_bottles": "plastic", 
        "plastic_detergent_bottles": "plastic",
        "plastic_food_containers": "plastic",
        "plastic_trash_bags": "plastic",
        "plastic_shopping_bags": "plastic",
        "plastic_straws": "plastic",
        "plastic_cup_lids": "plastic",
        "disposable_plastic_cutlery": "plastic",
        
        # Metal items  
        "aluminum_soda_cans": "metal",
        "aluminum_food_cans": "metal",
        "steel_food_cans": "metal",
        "aerosol_cans": "metal",
        
        # Glass items
        "glass_beverage_bottles": "glass",
        "glass_food_jars": "glass",
        "glass_cosmetic_containers": "glass",
        
        # Paper/Cardboard items
        "cardboard_boxes": "cardboard",
        "cardboard_packaging": "cardboard",
        "paper_cups": "paper",
        "magazines": "paper",
        "newspaper": "paper",
        "office_paper": "paper",
        
        # Other categories
        "clothing": "textile",
        "shoes": "textile",
        "styrofoam_cups": "styrofoam",
        "styrofoam_food_containers": "styrofoam",
        "food_waste": "organic",
        "coffee_grounds": "organic",
        "tea_bags": "organic",
        "eggshells": "organic"
    }
    
    # Get the category or use the label itself if not found
    category = category_map.get(label, label)
    return f"move_to_{category}_bin"

# -------------------------
# 7) Inference endpoint (UPDATED)
# -------------------------
@app.post("/api/v1/classify", response_model=ClassificationResponse)
async def classify_image(file: UploadFile = File(...)):
    logger.info(f"Classification request received: {file.filename}")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        if image.size[0] < 10 or image.size[1] < 10:
            raise HTTPException(status_code=400, detail="Image dimensions too small")
            
    except Exception as e:
        logger.error(f"Invalid image file: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    # Preprocessing and model prediction (unchanged)
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu()[0]
        confidence, idx = torch.max(probs, 0)
        idx = idx.item()
        confidence = float(confidence.item())

    label = CLASSES[idx]
    
    if confidence < CONFIDENCE_THRESHOLD:
        label = "unknown"
        
    # USE THE NEW SMART COMMAND GENERATOR
    ros_cmd = generate_smart_ros_command(label, confidence)
    
    logger.info(f"Prediction: {label} with confidence {confidence:.4f} ROS CMD:{ros_cmd}")
    
    return ClassificationResponse(
        label=label,
        confidence=confidence,
        ros_command=ros_cmd,
        classified_at=datetime.utcnow()
    )

# -------------------------
# 8) Debug endpoint to see top predictions
# -------------------------
@app.post("/api/v1/classify-debug")
async def classify_image_debug(file: UploadFile = File(...)):
    """Debug endpoint that shows top 5 predictions"""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    # Preprocessing (NO NORMALIZATION)
    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu()[0]
    
    # Get top 5 predictions
    top5_probs, top5_indices = torch.topk(probs, 5)
    
    top_predictions = []
    for i in range(5):
        idx = top5_indices[i].item()
        top_predictions.append({
            "label": CLASSES[idx],
            "confidence": float(top5_probs[i].item()),
            "index": idx
        })
    
    return {
        "top_predictions": top_predictions,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "image_size": image.size
    }

# -------------------------
# 9) Health endpoints
# -------------------------
@app.get("/health")
def health():
    return {
        "status": "ok", 
        "model_loaded": True, 
        "num_classes": NUM_CLASSES,
        "device": str(DEVICE),
        "preprocessing": "Resize(128,128) + ToTensor (NO NORMALIZATION)"
    }

# -------------------------
# 10) ROS-Compatible endpoint
# -------------------------
class ROSRequest(BaseModel):
    imageBase64: str
    imageName: str
    description: str
    robotId: str

class ROSResponse(BaseModel):
    classification: str
    confidence: float
    command: str
    success: bool
    message: str

@app.post("/api/robot/process-image", response_model=ROSResponse)
async def process_image_for_ros(request: ROSRequest):
    """Endpoint specifically for ROS integration"""
    try:
        logger.info(f"ROS request from {request.robotId}: {request.imageName}")
        
        # Decode base64 image
        image_data = base64.b64decode(request.imageBase64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Preprocess and classify
        input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1).cpu()[0]
            confidence, idx = torch.max(probs, 0)
            idx = idx.item()
            confidence = float(confidence.item())

        label = CLASSES[idx]
        
        # Apply confidence threshold
        if confidence < CONFIDENCE_THRESHOLD:
            label = "unknown"
            
        ros_cmd = generate_smart_ros_command(label, confidence)
        
        logger.info(f"ROS classification: {label} ({confidence:.2%}) -> {ros_cmd}")
        
        return ROSResponse(
            classification=label,
            confidence=confidence,
            command=ros_cmd,
            success=True,
            message=f"Processed {request.imageName}"
        )
        
    except Exception as e:
        logger.error(f"ROS processing error: {str(e)}")
        return ROSResponse(
            classification="unknown",
            confidence=0.0,
            command="move_to_unknown_bin",
            success=False,
            message=f"Error: {str(e)}"
        )

@app.get("/")
def root():
    return {"message": "Waste Classification API", "version": "1.0"}

@app.get("/rag-health")
def rag_health():
    """Check if RAG system is healthy"""
    if query_engine is None:
        return {"status": "error", "message": "RAG system not initialized"}
    
    try:
        # Test query
        test_response = query_engine.query("What is the gripper force for glass?")
        return {
            "status": "ok", 
            "message": "RAG system is working",
            "test_response": str(test_response)[:100] + "..." if test_response else "No response"
        }
    except Exception as e:
        return {"status": "error", "message": f"RAG test failed: {str(e)}"}

@app.get("/test-rag")
def test_rag():
    """Test the RAG system with a simple query"""
    if query_engine is None:
        return {"error": "RAG system not initialized"}
    
    try:
        # Test the RAG system
        test_query = "What is the gripper force for glass bottles?"
        response = query_engine.query(test_query)
        
        return {
            "status": "success",
            "query": test_query,
            "response": str(response),
            "rag_working": True
        }
    except Exception as e:
        return {"error": f"RAG test failed: {str(e)}", "rag_working": False}

@app.get("/classes")
def list_classes():
    return {"classes": CLASSES}

# FastAPI should run on port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)