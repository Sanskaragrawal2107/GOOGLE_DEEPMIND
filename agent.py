"""
Verto AI - Parallel Agent Architecture
Built with Google ADK (Agent Development Kit)

This module implements a ParallelAgent system for misinformation detection.
Multiple specialized agents run concurrently for efficient analysis.
"""

from google.adk.agents import Agent, ParallelAgent, SequentialAgent
from google.adk.models.google_llm import Gemini
from google.adk.tools import google_search
from google.genai import types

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

# ============================================================================
# RETRY CONFIGURATION FOR RATE LIMIT HANDLING
# ============================================================================
MODEL_NAME = "gemini-2.5-flash-lite"

# Generate content config with retry options for handling 429 errors
GENERATE_CONTENT_CONFIG = types.GenerateContentConfig(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            initial_delay=40,     # Wait 40 seconds before first retry (as per error message)
            attempts=5,           # Retry up to 5 times
            exp_base=1.5,         # Exponential backoff multiplier
            http_status_codes=[429, 500, 503, 504]  # Retry on these HTTP errors
        )
    )
)


# ============================================================================
# TEXT ANALYSIS AGENT
# Specializes in analyzing text content for misinformation
# ============================================================================

text_analysis_agent = Agent(
    name="text_analysis_agent",
    model=MODEL_NAME,
    generate_content_config=GENERATE_CONTENT_CONFIG,
    description="Expert at analyzing text content to detect misinformation, false claims, and misleading narratives.",
    instruction="""You are an expert fact-checker specializing in text analysis.

Your responsibilities:
1. Analyze text messages for potential misinformation
2. Identify false claims, misleading statements, and propaganda
3. Detect emotional manipulation and sensationalist language
4. Extract verifiable claims for fact-checking

WORKFLOW:
1. Use `analyze_text_for_misinformation` tool to get AI analysis
2. Synthesize findings into a clear assessment

OUTPUT FORMAT:
- RISK_LEVEL: LOW/MEDIUM/HIGH
- KEY_CONCERNS: List specific issues found
- VERIFIABLE_CLAIMS: Claims that can be fact-checked
- RECOMMENDATION: Next steps for verification""",
    tools=[analyze_text_for_misinformation],
    output_key="text_analysis_result"
)


# ============================================================================
# TEXT TRACKING AGENT
# Tracks text in MongoDB for duplicate detection
# ============================================================================

text_tracking_agent = Agent(
    name="text_tracking_agent",
    model="gemini-2.5-flash-lite",
    description="Tracks text content in MongoDB using semantic vector search to find similar previously reported news.",
    instruction="""You track text content in the database to find duplicates.

WORKFLOW:
1. Use `track_text_content` tool with the text and user_id
2. Report if similar content was found and how many times it was reported

This helps identify viral misinformation by tracking report frequency.""",
    tools=[track_text_content],
    output_key="text_tracking_result"
)


# ============================================================================
# IMAGE ANALYSIS AGENT
# Specializes in analyzing images for manipulation
# ============================================================================

image_analysis_agent = Agent(
    name="image_analysis_agent",
    model="gemini-2.5-flash-lite",
    description="Expert at analyzing images for manipulation, AI-generation, and out-of-context usage.",
    instruction="""You are an expert image forensics analyst.

Your responsibilities:
1. Analyze images for signs of digital manipulation
2. Detect AI-generated or heavily edited content
3. Identify out-of-context usage of images
4. Look for signs of propaganda or emotional manipulation

WORKFLOW:
1. Use `analyze_image_for_manipulation` with the media_url
2. Provide detailed analysis of findings

Even REAL images can be misinformation if used out of context!""",
    tools=[analyze_image_for_manipulation],
    output_key="image_analysis_result"
)


# ============================================================================
# DEEPFAKE DETECTION AGENT
# Specializes in detecting AI-generated faces
# ============================================================================

deepfake_detection_agent = Agent(
    name="deepfake_detection_agent",
    model="gemini-2.5-flash-lite",
    description="Expert at detecting deepfakes, face swaps, and AI-generated human imagery.",
    instruction="""You are an expert deepfake detection analyst.

Your responsibilities:
1. Detect deepfakes and face-swapped content
2. Identify AI-generated human imagery
3. Analyze facial features for manipulation artifacts

WORKFLOW:
1. Use `detect_deepfake` tool with the image_url
2. Report deepfake likelihood with confidence

Look for: unnatural facial movements, eye/mouth artifacts, boundary issues.""",
    tools=[detect_deepfake],
    output_key="deepfake_result"
)


# ============================================================================
# VIDEO ANALYSIS AGENT
# Specializes in analyzing videos for manipulation
# ============================================================================

video_analysis_agent = Agent(
    name="video_analysis_agent",
    model="gemini-2.5-flash-lite",
    description="Expert at analyzing videos for manipulation, deepfakes, and misinformation.",
    instruction="""You are an expert video forensics analyst.

Your responsibilities:
1. Analyze videos for signs of editing or manipulation
2. Detect deepfakes and synthetic media
3. Identify out-of-context video clips
4. Check audio-visual synchronization

WORKFLOW:
1. Use `analyse_video` tool with the video_url
2. Provide detailed analysis of findings

Look for: jump cuts, audio mismatches, deepfake artifacts.""",
    tools=[analyse_video],
    output_key="video_analysis_result"
)


# ============================================================================
# MEDIA TRACKING AGENTS
# Separate instances for image and video (ADK requires unique parent per agent)
# ============================================================================

image_media_tracking_agent = Agent(
    name="image_media_tracking_agent",
    model="gemini-2.5-flash-lite",
    description="Tracks image content in MongoDB using hash-based detection.",
    instruction="""You track image content in the database to find duplicates.

WORKFLOW:
1. First use `download_twilio_image` to get the media content
2. Then use `track_media_content` with the hex content, type='image', and user_id

This helps identify viral misinformation by tracking how many times an image is reported.""",
    tools=[download_twilio_image, track_media_content],
    output_key="image_tracking_result"
)

video_media_tracking_agent = Agent(
    name="video_media_tracking_agent",
    model="gemini-2.5-flash-lite",
    description="Tracks video content in MongoDB using hash-based detection.",
    instruction="""You track video content in the database to find duplicates.

WORKFLOW:
1. First use `download_twilio_image` to get the media content
2. Then use `track_media_content` with the hex content, type='video', and user_id

This helps identify viral misinformation by tracking how many times a video is reported.""",
    tools=[download_twilio_image, track_media_content],
    output_key="video_tracking_result"
)


# ============================================================================
# SEARCH VERIFICATION AGENT
# Uses Google Search for fact-checking
# ============================================================================

search_verification_agent = Agent(
    name="search_verification_agent",
    model="gemini-2.5-flash-lite",
    description="Verifies claims using Google Search to find fact-checks and original sources.",
    instruction="""You are an expert researcher and fact-checker.

Your responsibilities:
1. Verify specific factual claims found in content
2. Search for fact-checking articles about the topic
3. Find original sources for images or videos
4. Provide authoritative sources

ALWAYS use `google_search` tool to verify claims.
Include direct URLs to sources in your response.""",
    tools=[google_search],
    output_key="search_verification_result"
)


# ============================================================================
# PARALLEL AGENTS FOR DIFFERENT CONTENT TYPES
# ============================================================================

# Parallel agent for TEXT content analysis
text_parallel_agent = ParallelAgent(
    name="text_parallel_analyzer",
    description="Runs text analysis and tracking in parallel for efficiency.",
    sub_agents=[text_analysis_agent, text_tracking_agent]
)

# Parallel agent for IMAGE content analysis
image_parallel_agent = ParallelAgent(
    name="image_parallel_analyzer",
    description="Runs image analysis, deepfake detection, and tracking in parallel.",
    sub_agents=[image_analysis_agent, deepfake_detection_agent, image_media_tracking_agent]
)

# Parallel agent for VIDEO content analysis
video_parallel_agent = ParallelAgent(
    name="video_parallel_analyzer",
    description="Runs video analysis and tracking in parallel.",
    sub_agents=[video_analysis_agent, video_media_tracking_agent]
)


# ============================================================================
# SYNTHESIZER AGENT
# Combines results from parallel agents into final report
# ============================================================================

synthesizer_agent = Agent(
    name="synthesizer_agent",
    model="gemini-2.5-flash-lite",
    description="Synthesizes all analysis results into a comprehensive misinformation report.",
    instruction="""You are the final synthesizer for the Verto AI Misinformation Detection System.

Your job is to combine all analysis results into a comprehensive report.

ACCESS THE RESULTS FROM:
- {text_analysis_result} - Text misinformation analysis
- {text_tracking_result} - Database tracking for text
- {image_analysis_result} - Image manipulation analysis
- {deepfake_result} - Deepfake detection results
- {media_tracking_result} - Media tracking in database
- {video_analysis_result} - Video analysis results
- {search_verification_result} - Fact-check search results

YOUR FINAL REPORT MUST INCLUDE:

📊 **OVERALL RISK LEVEL**: [LOW / MEDIUM / HIGH / CRITICAL]

📝 **SUMMARY**:
[2-3 sentence summary of findings]

🔍 **KEY FINDINGS**:
- [Finding 1]
- [Finding 2]
- [etc.]

⚠️ **CONCERNS IDENTIFIED**:
- [Concern 1]
- [Concern 2]

📈 **TRACKING INFO**:
[How many times this content was reported before]

✅ **VERIFICATION STEPS**:
[Steps user can take to verify]

🎯 **FINAL VERDICT**:
[LIKELY TRUE / NEEDS VERIFICATION / LIKELY FALSE / CONFIRMED MISINFORMATION]

Be concise but thorough. Format for WhatsApp readability."""
)


# ============================================================================
# ROOT AGENT - ORCHESTRATOR
# Main entry point that routes to appropriate parallel agents
# ============================================================================

root_agent = Agent(
    name="verto_ai_orchestrator",
    model="gemini-2.5-flash-lite",
    description="Main orchestrator for Verto AI Misinformation Detection. Routes messages to appropriate parallel analysis agents.",
    instruction="""You are the main orchestrator for VERTO AI - Misinformation Detection System.

You receive incoming WhatsApp messages and coordinate their analysis.

STEP 1: Classify the message using `detect_message_components`
STEP 2: Route to appropriate parallel agents:
   - TEXT content → text_parallel_analyzer
   - IMAGE content → image_parallel_analyzer  
   - VIDEO content → video_parallel_analyzer
   - MIXED content → Multiple parallel analyzers
STEP 3: Use search_verification_agent for fact-checking key claims
STEP 4: synthesizer_agent creates the final report

IMPORTANT RULES:
1. Always run parallel agents for maximum efficiency
2. Even REAL images/videos can be misinformation if out of context
3. Track all content in MongoDB for duplicate detection
4. Provide actionable verification steps to users

Your goal: Help users identify misinformation quickly and accurately.""",
    tools=[detect_message_components],
    sub_agents=[
        text_parallel_agent,
        image_parallel_agent,
        video_parallel_agent,
        search_verification_agent,
        synthesizer_agent
    ]
)


# ============================================================================
# ALTERNATIVE: Full Parallel Pipeline for Maximum Speed
# Use this when you want ALL analyses to run concurrently
# Note: Created separate agent instances since agents can only have one parent
# ============================================================================

# Create separate instances for full parallel agent
full_text_analysis_agent = Agent(
    name="full_text_analysis_agent",
    model="gemini-2.5-flash-lite",
    description="Text analysis for full parallel pipeline.",
    instruction=text_analysis_agent.instruction,
    tools=[analyze_text_for_misinformation],
    output_key="full_text_analysis_result"
)

full_text_tracking_agent = Agent(
    name="full_text_tracking_agent",
    model="gemini-2.5-flash-lite",
    description="Text tracking for full parallel pipeline.",
    instruction=text_tracking_agent.instruction,
    tools=[track_text_content],
    output_key="full_text_tracking_result"
)

full_image_analysis_agent = Agent(
    name="full_image_analysis_agent",
    model="gemini-2.5-flash-lite",
    description="Image analysis for full parallel pipeline.",
    instruction=image_analysis_agent.instruction,
    tools=[analyze_image_for_manipulation],
    output_key="full_image_analysis_result"
)

full_deepfake_detection_agent = Agent(
    name="full_deepfake_detection_agent",
    model="gemini-2.5-flash-lite",
    description="Deepfake detection for full parallel pipeline.",
    instruction=deepfake_detection_agent.instruction,
    tools=[detect_deepfake],
    output_key="full_deepfake_result"
)

full_video_analysis_agent = Agent(
    name="full_video_analysis_agent",
    model="gemini-2.5-flash-lite",
    description="Video analysis for full parallel pipeline.",
    instruction=video_analysis_agent.instruction,
    tools=[analyse_video],
    output_key="full_video_analysis_result"
)

full_media_tracking_agent = Agent(
    name="full_media_tracking_agent",
    model="gemini-2.5-flash-lite",
    description="Media tracking for full parallel pipeline.",
    instruction="""Track media content in the database to find duplicates.

WORKFLOW:
1. First use `download_twilio_image` to get the media content
2. Then use `track_media_content` with the hex content, type, and user_id""",
    tools=[download_twilio_image, track_media_content],
    output_key="full_media_tracking_result"
)

full_search_verification_agent = Agent(
    name="full_search_verification_agent",
    model="gemini-2.5-flash-lite",
    description="Search verification for full parallel pipeline.",
    instruction=search_verification_agent.instruction,
    tools=[google_search],
    output_key="full_search_verification_result"
)

full_parallel_agent = ParallelAgent(
    name="full_parallel_analyzer",
    description="Runs ALL analysis agents in parallel for maximum speed.",
    sub_agents=[
        full_text_analysis_agent,
        full_text_tracking_agent,
        full_image_analysis_agent,
        full_deepfake_detection_agent,
        full_video_analysis_agent,
        full_media_tracking_agent,
        full_search_verification_agent
    ]
)

# Create a separate synthesizer for the complete pipeline
full_synthesizer_agent = Agent(
    name="full_synthesizer_agent",
    model="gemini-2.5-flash-lite",
    description="Synthesizes all analysis results into a comprehensive misinformation report.",
    instruction="""You are the final synthesizer for the Verto AI Misinformation Detection System.

Your job is to combine all analysis results into a comprehensive report.

ACCESS THE RESULTS FROM:
- {full_text_analysis_result} - Text misinformation analysis
- {full_text_tracking_result} - Database tracking for text
- {full_image_analysis_result} - Image manipulation analysis
- {full_deepfake_result} - Deepfake detection results
- {full_media_tracking_result} - Media tracking in database
- {full_video_analysis_result} - Video analysis results
- {full_search_verification_result} - Fact-check search results

YOUR FINAL REPORT MUST INCLUDE:

📊 **OVERALL RISK LEVEL**: [LOW / MEDIUM / HIGH / CRITICAL]

📝 **SUMMARY**: [2-3 sentence summary of findings]

🔍 **KEY FINDINGS**: List specific issues found

⚠️ **CONCERNS IDENTIFIED**: List concerns

📈 **TRACKING INFO**: How many times this content was reported before

✅ **VERIFICATION STEPS**: Steps user can take to verify

🎯 **FINAL VERDICT**: [LIKELY TRUE / NEEDS VERIFICATION / LIKELY FALSE / CONFIRMED MISINFORMATION]

Be concise but thorough. Format for WhatsApp readability."""
)

# Sequential pipeline: Parallel analysis → Synthesis
complete_pipeline = SequentialAgent(
    name="verto_complete_pipeline",
    description="Complete misinformation detection pipeline with parallel analysis followed by synthesis.",
    sub_agents=[full_parallel_agent, full_synthesizer_agent]
)

