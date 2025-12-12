"""
Verto AI - Tools Module
All tools are defined as FunctionTools for Google ADK ParallelAgent
"""

import json
import os
import io
import time
import hashlib
import requests
from datetime import datetime
from typing import Dict, Any

from google import genai
from google.genai import types
from gradio_client import Client, handle_file
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

# ===================== CLIENTS INITIALIZATION =====================
gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://sanskaragrawal230025_db_user:tusH85CHchtF97D4@verto.banf0jp.mongodb.net/?retryWrites=true&w=majority&appName=verto")
mongo_client = MongoClient(MONGO_URI)
db = mongo_client["verto"]
collection = db["reported_news"]


# ===================== TOOL FUNCTIONS =====================

def download_twilio_image(media_url: str) -> Dict[str, Any]:
    """
    Downloads image from Twilio media URL.
    
    Args:
        media_url: The Twilio media URL to download from.
    
    Returns:
        Dictionary with status, content as hex string, and mime_type.
    """
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    try:
        response = requests.get(
            media_url, 
            auth=(account_sid, auth_token), 
            stream=True
        )
        response.raise_for_status()
        mime_type = response.headers.get("content-type", "image/jpeg")
        return {
            "status": "success",
            "content_hex": response.content.hex(),
            "mime_type": mime_type
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyse_video(video_url: str) -> Dict[str, Any]:
    """
    Analyzes video for deepfake/misinformation detection using Gemini.
    
    Args:
        video_url: The Twilio video URL to analyze.
    
    Returns:
        Dictionary with analysis results about whether the video is fake or real.
    """
    try:
        resp = requests.get(
            video_url, 
            auth=(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
        )
        video_file = gemini_client.files.upload(
            file=io.BytesIO(resp.content), 
            config={"mime_type": "video/mp4"}
        )
        
        # Wait for video processing
        while gemini_client.files.get(name=video_file.name).state != "ACTIVE":
            time.sleep(2)
        
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=[
                types.Part.from_uri(file_uri=video_file.uri, mime_type="video/mp4"),
                "Describe this video. Analyze if it's fake or real along with detailed reasoning. Check for signs of manipulation, deepfake artifacts, or out-of-context usage."
            ]
        )
        return {
            "status": "success",
            "analysis": response.text,
            "warning": "Even if real, video may be used out-of-context with false claims"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def detect_deepfake(image_url: str) -> Dict[str, Any]:
    """
    Detects if an image is a deepfake using HuggingFace model.
    
    Args:
        image_url: URL of the image to analyze for deepfake detection.
    
    Returns:
        Dictionary with deepfake detection results and confidence score.
    """
    try:
        hf_token = os.getenv("HF_TOKEN")
        client = Client(
            "sanskar2107/deepfake-detection",
            headers={"Authorization": f"Bearer {hf_token}"}
        )
        result = client.predict(
            image=handle_file(image_url),
            api_name="/predict_image"
        )
        return {
            "status": "success",
            "deepfake_result": str(result[0]),
            "is_deepfake": "fake" in str(result[0]).lower() or "synthetic" in str(result[0]).lower(),
            "warning": "Even if real, image may be used out-of-context with false claims"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def detect_message_components(message_body: str, media_url: str, media_content_type: str) -> Dict[str, Any]:
    """
    Detects all components in the incoming message.
    
    Args:
        message_body: The text content of the message.
        media_url: URL of attached media (if any).
        media_content_type: MIME type of the media.
    
    Returns:
        Dictionary with list of detected content types (text, image, video).
    """
    detected_types = []
    
    if message_body and message_body.strip():
        detected_types.append('text')
    
    if media_url and media_content_type:
        if media_content_type.startswith('image/'):
            detected_types.append('image')
        elif media_content_type.startswith('video/'):
            detected_types.append('video')
    
    return {
        "status": "success",
        "detected_types": detected_types,
        "has_text": 'text' in detected_types,
        "has_image": 'image' in detected_types,
        "has_video": 'video' in detected_types
    }


def get_gemini_embedding(text: str) -> list:
    """
    Generates a 768-dimensional vector embedding using Gemini.
    
    Args:
        text: The text to generate embedding for.
    
    Returns:
        List of float values representing the embedding.
    """
    result = gemini_client.models.embed_content(
        model="text-embedding-004",
        contents=text
    )
    return result.embeddings[0].values


def track_text_content(text: str, user_id: str) -> Dict[str, Any]:
    """
    Tracks text content using semantic search with MongoDB Vector Search.
    Finds similar previously reported news and increments count.
    
    Args:
        text: The text content to track.
        user_id: User ID reporting the content.
    
    Returns:
        Dictionary with tracking status and report count.
    """
    try:
        # Generate embedding vector
        vector = get_gemini_embedding(text)
        
        # Perform vector search
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "embedding",
                    "queryVector": vector,
                    "numCandidates": 100,
                    "limit": 1
                }
            },
            {
                "$project": {
                    "text_content": 1,
                    "count": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]
        
        results = list(collection.aggregate(pipeline))
        existing_doc = results[0] if results else None
        
        # Similarity threshold: 0.90
        if existing_doc and existing_doc['score'] > 0.90:
            collection.update_one(
                {"_id": existing_doc["_id"]},
                {
                    "$inc": {"count": 1},
                    "$push": {"reporters": user_id},
                    "$set": {"last_reported_at": datetime.now()}
                }
            )
            return {
                "status": "found_similar",
                "previous_count": existing_doc["count"] + 1,
                "similarity_score": round(existing_doc['score'], 3),
                "message": f"Similar news found! Reported {existing_doc['count'] + 1} times."
            }
        else:
            # Insert new document
            new_doc = {
                "content_type": "text",
                "text_content": text,
                "embedding": vector,
                "count": 1,
                "status": "pending_review",
                "first_reported_at": datetime.now(),
                "last_reported_at": datetime.now(),
                "reporters": [user_id]
            }
            collection.insert_one(new_doc)
            return {
                "status": "new_entry",
                "count": 1,
                "message": "First time this news has been reported."
            }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def track_media_content(media_content_hex: str, content_type: str, user_id: str) -> Dict[str, Any]:
    """
    Tracks image/video content using hash-based detection in MongoDB.
    
    Args:
        media_content_hex: Media content as hex string.
        content_type: Type of media ('image' or 'video').
        user_id: User ID reporting the content.
    
    Returns:
        Dictionary with tracking status and report count.
    """
    try:
        media_bytes = bytes.fromhex(media_content_hex)
        content_hash = hashlib.sha256(media_bytes).hexdigest()
        
        existing_doc = collection.find_one({"content_hash": content_hash})
        
        if existing_doc:
            collection.update_one(
                {"_id": existing_doc["_id"]},
                {
                    "$inc": {"count": 1},
                    "$push": {"reporters": user_id},
                    "$set": {"last_reported_at": datetime.now()}
                }
            )
            return {
                "status": "found_duplicate",
                "previous_count": existing_doc["count"] + 1,
                "message": f"This {content_type} has been reported {existing_doc['count'] + 1} times before."
            }
        else:
            new_doc = {
                "content_type": content_type,
                "content_hash": content_hash,
                "count": 1,
                "status": "pending_review",
                "first_reported_at": datetime.now(),
                "last_reported_at": datetime.now(),
                "reporters": [user_id]
            }
            collection.insert_one(new_doc)
            return {
                "status": "new_entry",
                "count": 1,
                "message": f"First time this {content_type} has been reported."
            }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyze_text_for_misinformation(text: str) -> Dict[str, Any]:
    """
    Analyzes text content for misinformation indicators using Gemini.
    
    Args:
        text: The text content to analyze.
    
    Returns:
        Dictionary with misinformation analysis results.
    """
    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=f"""You are a misinformation detection expert. Analyze the following text for:
1. Factual accuracy indicators
2. Emotional manipulation tactics
3. Sensationalist language
4. Missing context
5. Verifiable claims

Text to analyze:
{text}

Provide a structured analysis with:
- CREDIBILITY_SCORE (0-100)
- KEY_CONCERNS (list)
- FACTUAL_CLAIMS (list of claims that can be verified)
- RECOMMENDATION (LIKELY_TRUE / NEEDS_VERIFICATION / LIKELY_FALSE)
"""
        )
        return {
            "status": "success",
            "analysis": response.text,
            "warning": "Specific claims should be cross-verified with trusted sources"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyze_image_for_manipulation(image_url: str) -> Dict[str, Any]:
    """
    Analyzes image for manipulation, AI-generation, and context.
    
    Args:
        image_url: URL of the image to analyze.
    
    Returns:
        Dictionary with image analysis results.
    """
    try:
        # Download image first
        response = requests.get(
            image_url,
            auth=(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN")),
            stream=True
        )
        response.raise_for_status()
        image_data = response.content
        
        # Analyze with Gemini
        gemini_response = gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_data, mime_type="image/jpeg"),
                """Analyze this image for:
1. Signs of digital manipulation or editing
2. AI-generation artifacts
3. Context clues (location, time, event)
4. Potential for misuse in misinformation

Provide:
- DESCRIPTION: What the image shows
- MANIPULATION_LIKELIHOOD: LOW/MEDIUM/HIGH
- AI_GENERATED_LIKELIHOOD: LOW/MEDIUM/HIGH
- CONTEXT_CONCERNS: Any issues with potential out-of-context usage
- VERIFICATION_STEPS: How to verify this image's authenticity"""
            ]
        )
        return {
            "status": "success",
            "analysis": gemini_response.text
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
