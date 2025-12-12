"""
Verto AI - FastAPI Webhook for Twilio WhatsApp Integration
This module provides the webhook endpoint for receiving WhatsApp messages
and processing them through the parallel agent system.
"""

import os
import asyncio
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, Request, Response
from fastapi.responses import PlainTextResponse
from twilio.twiml.messaging_response import MessagingResponse
from dotenv import load_dotenv

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import root_agent, complete_pipeline

load_dotenv()

# ===================== GLOBAL INSTANCES =====================
APP_NAME = "verto_ai"
session_service: Optional[InMemorySessionService] = None
runner: Optional[Runner] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the agent runner on startup."""
    global session_service, runner
    
    print("🚀 Starting Verto AI Agent...")
    
    # Initialize session service and runner
    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,  # Using the main orchestrator agent
        app_name=APP_NAME,
        session_service=session_service
    )
    
    print("✅ Verto AI Agent initialized successfully!")
    
    yield
    
    print("👋 Shutting down Verto AI Agent...")


# Create FastAPI app
app = FastAPI(
    title="Verto AI - Misinformation Detection",
    description="WhatsApp bot for detecting misinformation using Google ADK parallel agents",
    version="1.0.0",
    lifespan=lifespan
)


async def run_agent(user_id: str, message: str, media_url: Optional[str] = None, media_type: Optional[str] = None) -> str:
    """
    Run the parallel agent to analyze the incoming message.
    
    Args:
        user_id: WhatsApp user phone number
        message: Text message content
        media_url: URL of attached media (if any)
        media_type: MIME type of the media
    
    Returns:
        Agent's response as a string
    """
    global session_service, runner
    
    if not runner or not session_service:
        return "❌ Agent not initialized. Please try again later."
    
    # Create or get session for this user
    session_id = f"session_{user_id.replace('+', '').replace(':', '_')}"
    
    try:
        session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id
        )
        if not session:
            session = await session_service.create_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id
            )
    except Exception:
        session = await session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id
        )
    
    # Prepare the message for the agent
    if media_url:
        user_message = f"""Analyze this message for misinformation:

📱 User: {user_id}
📝 Text: {message or "No text provided"}
🖼️ Media URL: {media_url}
📎 Media Type: {media_type}

Please run all appropriate analysis tools in parallel and provide a comprehensive report."""
    else:
        user_message = f"""Analyze this message for misinformation:

📱 User: {user_id}
📝 Text: {message}

Please analyze this text for misinformation and provide a comprehensive report."""
    
    # Run the agent
    try:
        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        )
        
        final_response = ""
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content
        ):
            # Collect the agent's response
            if hasattr(event, 'content') and event.content:
                for part in event.content.parts:
                    if hasattr(part, 'text') and part.text:
                        final_response = part.text  # Keep the last response
        
        return final_response if final_response else "No analysis result generated."
        
    except Exception as e:
        print(f"❌ Agent error: {e}")
        return f"⚠️ Analysis error: {str(e)}"


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Verto AI - Misinformation Detection",
        "version": "1.0.0",
        "agent": root_agent.name if root_agent else "Not loaded"
    }


@app.get("/health")
async def health_check():
    """Health check for deployment services."""
    return {"status": "healthy", "agent_ready": runner is not None}


@app.post("/webhook")
async def twilio_webhook(
    Body: str = Form(default=""),
    From: str = Form(default=""),
    To: str = Form(default=""),
    NumMedia: str = Form(default="0"),
    MediaUrl0: Optional[str] = Form(default=None),
    MediaContentType0: Optional[str] = Form(default=None),
):
    """
    Twilio WhatsApp webhook endpoint.
    
    Receives incoming WhatsApp messages and processes them through the agent.
    """
    print(f"📩 Incoming message from {From}")
    print(f"   Body: {Body[:100]}..." if len(Body) > 100 else f"   Body: {Body}")
    print(f"   Media: {NumMedia} attachments")
    
    # Extract media info
    media_url = MediaUrl0 if int(NumMedia) > 0 else None
    media_type = MediaContentType0 if int(NumMedia) > 0 else None
    
    if media_url:
        print(f"   Media URL: {media_url}")
        print(f"   Media Type: {media_type}")
    
    # Run the agent analysis
    try:
        response_text = await run_agent(
            user_id=From,
            message=Body,
            media_url=media_url,
            media_type=media_type
        )
    except Exception as e:
        print(f"❌ Error processing message: {e}")
        response_text = "⚠️ Sorry, an error occurred while analyzing your message. Please try again."
    
    # Create Twilio response
    twilio_response = MessagingResponse()
    
    # Split long messages if needed (WhatsApp limit is ~4096 chars)
    if len(response_text) > 4000:
        # Send in chunks
        chunks = [response_text[i:i+4000] for i in range(0, len(response_text), 4000)]
        for chunk in chunks:
            twilio_response.message(chunk)
    else:
        twilio_response.message(response_text)
    
    return Response(
        content=str(twilio_response),
        media_type="application/xml"
    )


@app.post("/analyze")
async def analyze_content(
    text: Optional[str] = Form(default=None),
    media_url: Optional[str] = Form(default=None),
    media_type: Optional[str] = Form(default=None),
    user_id: str = Form(default="api_user")
):
    """
    Direct API endpoint for content analysis (without Twilio).
    
    Useful for testing or integrating with other services.
    """
    if not text and not media_url:
        return {"error": "Please provide either text or media_url"}
    
    response_text = await run_agent(
        user_id=user_id,
        message=text or "",
        media_url=media_url,
        media_type=media_type
    )
    
    return {
        "status": "success",
        "user_id": user_id,
        "analysis": response_text
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "verto_ai.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
