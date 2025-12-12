# 🛡️ Verto AI - Misinformation Detection Agent

A powerful **Parallel Agent System** built with **Google ADK (Agent Development Kit)** for detecting misinformation in WhatsApp messages. The system analyzes text, images, and videos using multiple specialized AI agents running concurrently.

![Google ADK](https://img.shields.io/badge/Google%20ADK-Parallel%20Agents-blue)
![Python](https://img.shields.io/badge/Python-3.12+-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Webhook-red)
![Gemini](https://img.shields.io/badge/Gemini-2.5--flash--lite-purple)

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     VERTO AI ORCHESTRATOR                       │
│                    (root_agent - Main Entry)                    │
└────────────────────────────┬────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  TEXT PARALLEL  │ │ IMAGE PARALLEL  │ │ VIDEO PARALLEL  │
│     AGENT       │ │     AGENT       │ │     AGENT       │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘
         │                   │                   │
    ┌────┴────┐         ┌────┼────┐         ┌────┴────┐
    ▼         ▼         ▼    ▼    ▼         ▼         ▼
┌───────┐ ┌───────┐ ┌─────┐┌────┐┌────┐ ┌───────┐ ┌───────┐
│ Text  │ │ Text  │ │Image││Deep││Track│ │ Video │ │ Media │
│Analyze│ │ Track │ │Anal.││fake││Media│ │Analyze│ │ Track │
└───────┘ └───────┘ └─────┘└────┘└────┘ └───────┘ └───────┘
         │                   │                   │
         └───────────────────┼───────────────────┘
                             ▼
                  ┌─────────────────────┐
                  │  SYNTHESIZER AGENT  │
                  │  (Final Report)     │
                  └─────────────────────┘
```

## ✨ Features

- **🚀 Parallel Processing**: Multiple agents run concurrently for fast analysis
- **📝 Text Analysis**: Detects misinformation, propaganda, and emotional manipulation
- **🖼️ Image Analysis**: Identifies manipulated, AI-generated, and out-of-context images
- **🎬 Video Analysis**: Analyzes videos for deepfakes and manipulation
- **🔍 Deepfake Detection**: Uses HuggingFace model for face authenticity detection
- **📊 MongoDB Tracking**: Tracks reported content with vector search for duplicates
- **🌐 Google Search**: Fact-checks claims using Google Search
- **📱 WhatsApp Integration**: Twilio webhook for receiving WhatsApp messages
- **⚡ Retry Handling**: Built-in retry configuration for rate limit (429) errors

## 📁 Project Structure

```
verto_ai/
├── __init__.py     # Module exports
├── agent.py        # Parallel agent definitions
├── app.py          # FastAPI webhook server
└── tools.py        # Tool functions for agents
```

## 🛠️ Installation

### Prerequisites
- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- Google API Key (Gemini)
- Twilio Account (for WhatsApp)
- MongoDB Atlas (for tracking)
- HuggingFace Token (for deepfake detection)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/Sanskaragrawal2107/GOOGLE_DEEPMIND.git
cd GOOGLE_DEEPMIND
```

2. **Install dependencies**
```bash
uv sync
```

3. **Create `.env` file**
```env
GOOGLE_API_KEY=your_google_api_key
TWILIO_ACCOUNT_SID=your_twilio_sid
TWILIO_AUTH_TOKEN=your_twilio_token
MONGO_URI=your_mongodb_uri
HF_TOKEN=your_huggingface_token
```

4. **Run the server**
```bash
uv run uvicorn verto_ai.app:app --host 0.0.0.0 --port 8000 --reload
```

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Health status |
| `/webhook` | POST | Twilio WhatsApp webhook |
| `/analyze` | POST | Direct API for analysis |

### Twilio Configuration
Set your webhook URL in Twilio to:
```
https://your-domain.com/webhook
```

## 🤖 Agents

### Individual Agents
| Agent | Purpose |
|-------|---------|
| `text_analysis_agent` | Analyzes text for misinformation |
| `text_tracking_agent` | Tracks text in MongoDB |
| `image_analysis_agent` | Analyzes images for manipulation |
| `deepfake_detection_agent` | Detects deepfakes |
| `video_analysis_agent` | Analyzes videos |
| `media_tracking_agent` | Tracks media by hash |
| `search_verification_agent` | Fact-checks using Google Search |
| `synthesizer_agent` | Creates final report |

### Parallel Agents
| Agent | Sub-Agents |
|-------|------------|
| `text_parallel_agent` | text_analysis + text_tracking |
| `image_parallel_agent` | image_analysis + deepfake + tracking |
| `video_parallel_agent` | video_analysis + tracking |
| `full_parallel_agent` | ALL agents in parallel |

## 🔧 Tools

| Tool | Description |
|------|-------------|
| `download_twilio_image` | Downloads media from Twilio URLs |
| `analyse_video` | Analyzes video with Gemini |
| `detect_deepfake` | Detects deepfakes (HuggingFace) |
| `detect_message_components` | Classifies message type |
| `track_text_content` | Vector search in MongoDB |
| `track_media_content` | Hash-based media tracking |
| `analyze_text_for_misinformation` | Text analysis with Gemini |
| `analyze_image_for_manipulation` | Image analysis with Gemini |

## 📊 Output Format

The agent provides structured reports:

```
📊 OVERALL RISK LEVEL: [LOW / MEDIUM / HIGH / CRITICAL]

📝 SUMMARY: Brief summary of findings

🔍 KEY FINDINGS:
- Finding 1
- Finding 2

⚠️ CONCERNS IDENTIFIED:
- Concern 1
- Concern 2

📈 TRACKING INFO: Report count

✅ VERIFICATION STEPS: How to verify

🎯 FINAL VERDICT: [LIKELY TRUE / NEEDS VERIFICATION / LIKELY FALSE]
```

## 🔄 Rate Limit Handling

The agents include built-in retry configuration for handling 429 errors:

```python
GENERATE_CONTENT_CONFIG = types.GenerateContentConfig(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            initial_delay=40,
            attempts=5,
            exp_base=1.5,
            http_status_codes=[429, 500, 503, 504]
        )
    )
)
```

## 📝 License

MIT License

## 👨‍💻 Author

**Sanskar Agrawal**
- GitHub: [@Sanskaragrawal2107](https://github.com/Sanskaragrawal2107)

---

Built with ❤️ using [Google ADK](https://google.github.io/adk-docs/)
