"""
Verto AI - Misinformation Detection with Parallel Agents
Built with Google ADK (Agent Development Kit)
"""

from .agent import (
    # Individual specialized agents
    text_analysis_agent,
    text_tracking_agent,
    image_analysis_agent,
    deepfake_detection_agent,
    video_analysis_agent,
    image_media_tracking_agent,
    video_media_tracking_agent,
    search_verification_agent,
    synthesizer_agent,
    
    # Parallel agent groups
    text_parallel_agent,
    image_parallel_agent,
    video_parallel_agent,
    
    # Main orchestrator
    root_agent,
    
    # Full parallel pipeline
    full_parallel_agent,
    complete_pipeline,
)

from .tools import (
    download_twilio_image,
    analyse_video,
    detect_deepfake,
    detect_message_components,
    track_text_content,
    track_media_content,
    analyze_text_for_misinformation,
    analyze_image_for_manipulation,
)

__all__ = [
    # Main Agents
    "root_agent",
    
    # Individual Analysis Agents
    "text_analysis_agent",
    "text_tracking_agent",
    "image_analysis_agent",
    "deepfake_detection_agent",
    "video_analysis_agent",
    "image_media_tracking_agent",
    "video_media_tracking_agent",
    "search_verification_agent",
    "synthesizer_agent",
    
    # Parallel Agents
    "text_parallel_agent",
    "image_parallel_agent",
    "video_parallel_agent",
    "full_parallel_agent",
    "complete_pipeline",
    
    # Tools
    "download_twilio_image",
    "analyse_video",
    "detect_deepfake",
    "detect_message_components",
    "track_text_content",
    "track_media_content",
    "analyze_text_for_misinformation",
    "analyze_image_for_manipulation",
]
