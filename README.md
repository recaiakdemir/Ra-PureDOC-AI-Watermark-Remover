# PureDoc - AI Document Watermark Remover

AI-powered watermark removal for PDF documents and images. Clean your documents with intelligent detection and AI inpainting technology.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-orange)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue)](https://www.docker.com/)

---

## Features

- **3 Detection Modes**:
  - **Manual (Draw)**: Draw rectangles over watermark areas on each page
  - **Auto (NotebookLM)**: Automatic detection of NotebookLM watermarks using OCR
  - **Custom**: Detect custom keywords using OCR-based detection

- **AI-Powered Cleaning**: Uses LaMa (Large Mask Inpainting) model for seamless watermark removal
- **PDF Support**: Process multi-page PDFs with page-by-page preview
- **Image Support**: PNG, JPG, JPEG formats
- **Comparison View**: Side-by-side original vs cleaned results
- **Session Management**: Track and manage all cleaned files within session
- **Modern UI**: Clean, responsive dark-themed interface with gradient effects

---

## Preview

| Original | Cleaned |
|----------|---------|
| ![Original](assets/PDF1-Before.png) | ![Cleaned](assets/PDF1-After.png) |
| ![Original](assets/PDF2-Before.png) | ![Cleaned](assets/PDF2-After.png) |
| ![Original](assets/GeminiGenerated-Pic-Before.png) | ![Cleaned](assets/GeminiGenerated-Pic-After.png) |

---

## Quick Start - Recommended: Docker (Complete Solution)

### Why Docker?

We **strongly recommend running the entire application with Docker** because:

1. **IOPaint Compatibility**: IOPaint requires complex system dependencies (CUDA, specific PyTorch versions) that are pre-configured in our Docker images
2. **No Manual Setup**: No need to download LaMa model or configure Python environments
3. **GPU Ready**: NVIDIA GPU support is pre-configured
4. **System Isolation**: No conflicts with existing Python packages
5. **Works Out of Box**: Pull, run, done!

### Docker (Recommended - Complete Solution)

```bash
# GPU Version (Recommended - Faster Processing)
docker-compose --profile gpu up -d

# CPU Version (No GPU required)
docker-compose --profile cpu up -d

# Access at: http://localhost:5000
```

That's it! Docker handles everything - Flask app + IOPaint AI server.

---

## Quick Start - Local Development

If you prefer running Python directly, follow these steps:

### Prerequisites

- Python 3.10+
- 4GB RAM minimum (8GB recommended for AI features)
- CUDA-capable GPU recommended (for faster AI processing)

### Option A: Run Flask Locally + IOPaint in Docker

This is the recommended hybrid approach:

```bash
# Step 1: Start only IOPaint with Docker
docker run -d --name iopaint -p 7860:7860 rakdemir/iopaint-gpu:latest
# OR for CPU:
docker run -d --name iopaint -p 7860:7860 rakdemir/iopaint-cpu:latest

# Step 2: Run Flask app locally
pip install -r requirements.txt
python -m iopaint download --model lama  # Download AI model
python app.py
```

### Option B: Full Local Python Setup

```bash
# Clone the repository
git clone  https://github.com/recaiakdemir/Ra-PureDOC-AI-Watermark-Remover.git
cd ra-puredoc-ai-watermark-remover

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Download LaMa model
python -m iopaint download --model lama

# Terminal 1: Start IOPaint
python -m iopaint start --model lama --device cuda --port 7860

# Terminal 2: Run Flask app
python app.py
```

---

## GPU Setup for Windows (WSL2 + Docker Desktop)

### Prerequisites

For GPU acceleration on Windows, you need to set up WSL2 with NVIDIA drivers:

### Step 1: Enable WSL2

```powershell
# Run as Administrator in PowerShell
wsl --install
```

### Step 2: Install NVIDIA Drivers in WSL2

```powershell
# Download and install NVIDIA driver for WSL2
# Visit: https://developer.nvidia.com/cuda/wsl-download
# Select: WSL2-Ubuntu-2024.x.x (or latest)
```

### Step 3: Install Docker Desktop with GPU Support

1. Download Docker Desktop from https://www.docker.com/products/docker-desktop
2. During installation, enable WSL2 backend
3. After installation, go to Settings → Resources → WSL Integration
4. Enable integration with your Ubuntu distribution

### Step 4: Verify NVIDIA Docker Setup

```bash
# Open Ubuntu terminal (WSL2)
nvidia-smi

# Test NVIDIA Docker
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### Step 5: Run with GPU Profile

```bash
# Navigate to project
cd /mnt/d/Desktop/Calismalar/ArtechNOVA/NotebookLm/prod-ready

# Run with GPU profile
docker-compose --profile gpu up -d

# Check GPU usage
docker stats
```

---

## CPU vs GPU Performance Comparison

| Aspect | CPU | GPU (NVIDIA) |
|--------|-----|--------------|
| **Processing Speed** | 30-60 sec/page | 3-8 sec/page |
| **Memory Usage** | 2-4 GB | 4-8 GB |
| **Model Quality** | Good | Excellent |
| **Recommended For** | Testing, small files | Production, batch processing |
| **Cost** | Free (uses existing CPU) | Requires GPU |
| **Power Consumption** | Lower | Higher |

### Recommendation

- **GPU**: 7-10x faster processing, better quality results
- **CPU**: Use for development/testing or systems without GPU

---

## Docker Profile Commands

### Available Profiles

| Profile | Services | Use Case |
|---------|----------|----------|
| `gpu` | ra-puredoc-gpu + iopaint-gpu | NVIDIA GPU available |
| `cpu` | ra-puredoc-cpu + iopaint-cpu | No GPU or testing |

### Running with Profiles

```bash
# Start GPU services (default)
docker-compose --profile gpu up -d

# Start CPU services
docker-compose --profile cpu up -d

# Run in foreground (see logs)
docker-compose --profile gpu up

# Stop services
docker-compose down

# View running containers
docker-compose ps

# View logs
docker-compose logs -f

# Rebuild and start
docker-compose --profile gpu build && docker-compose --profile gpu up -d
```

---

## Pre-built Docker Hub Images

The following images are pre-built and available on Docker Hub:

### PureDoc Application Images
```bash
# GPU Version
docker pull rakdemir/ra-puredoc-gpu:latest

# CPU Version
docker pull rakdemir/ra-puredoc-cpu:latest
```

### IOPaint AI Server Images
```bash
# GPU Version
docker pull rakdemir/iopaint-gpu:latest

# CPU Version
docker pull rakdemir/iopaint-cpu:latest
```

---

## Configuration

### Environment Variables

The application uses a `.env` file for configuration:

| Variable | Default | Description |
|----------|---------|-------------|
| `IOPAINT_URL` | http://host.docker.internal:7860 | IOPaint server URL |
| `FLASK_PORT` | 5000 | Application port |

### .env File

```bash
# Edit .env before running Docker
IOPAINT_URL=http://host.docker.internal:7860
FLASK_PORT=5000
```

### IOPaint URL Settings

| Setting | Value | Use Case |
|---------|-------|----------|
| Docker to Host | `http://host.docker.internal:7860` | Default - container accessing host |
| Same Network | `http://iopaint:7860` | Docker Compose network |
| Network IP | `http://192.168.x.x:7860` | Remote server |
| Local Dev | `http://localhost:7860` | Direct Python |

---

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                        PureDoc App                          │
│                      (Flask :5000)                          │
├─────────────────────────────────────────────────────────────┤
│  - File Upload & Processing                                 │
│  - PDF to Image Conversion                                 │
│  - Session Management                                       │
│  - API Endpoints (/upload, /process, /detect)               │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
┌───────────────────┐      ┌─────────────────────┐
│   IOPaint Server  │      │     EasyOCR         │
│   (LaMa Model)   │      │   (Watermark        │
│   Port: 7860     │      │    Detection)       │
└───────────────────┘      └─────────────────────┘
```

### Technology Stack

- **Backend**: Flask 3.0+, Python 3.10+
- **AI/ML**: PyTorch, IOPaint (LaMa model), EasyOCR
- **Image Processing**: OpenCV, Pillow, PyMuPDF
- **Frontend**: Vanilla HTML/CSS/JS with dark theme
- **Containerization**: Docker, Docker Compose

---

## Usage

### Using the Application

1. **Upload**: Drag & drop a PDF or image file (PDF, PNG, JPG supported)
2. **Select Mode**:
   - **Draw**: Manually draw rectangles over watermark areas
   - **Auto**: Automatically detects NotebookLM watermarks
   - **Custom**: Enter custom keywords to detect text watermarks
3. **Preview**: Click "Preview" to see detected areas highlighted
4. **Process**: Click "Clean" to remove watermarks
5. **Download**: Get your cleaned document or view comparison

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main application page |
| `/upload` | POST | Upload PDF or image file |
| `/detect` | POST | Detect watermarks using OCR |
| `/process` | POST | Process and remove watermarks |
| `/status` | GET | Check IOPaint server status |
| `/cleaned-files` | GET/POST | Manage cleaned files in session |

---

## Project Structure

```
puredoc/
├── app.py                      # Main Flask application
├── docker-compose.yml           # Docker Compose configuration
├── requirements.txt             # Python dependencies
├── .env                        # Environment variables
├── .env.example                # Environment template
├── .gitignore                  # Git ignore rules
├── .dockerignore               # Docker ignore rules
├── LICENSE                     # MIT License
├── README.md                   # This file
│
├── Docker/
│   ├── Ra-Puredoc/
│   │   ├── DockerfileCPU       # CPU-only Flask app image
│   │   └── DockerfileGPU       # GPU-enabled Flask app image
│   └── iopaint/
│       ├── DockerfileCPU       # IOPaint CPU image
│       └── DockerfileGPU       # IOPaint GPU image
│
├── templates/
│   └── index.html              # Frontend UI
│
├── static/
│   ├── logo/
│   │   └── logo.png            # Application logo
│   └── uploads/                # User uploaded files (runtime)
│
└── assets/
    ├── PDF1-Before.png
    ├── PDF1-After.png
    ├── PDF2-Before.png
    ├── PDF2-After.png
    ├── GeminiGenerated-Pic-Before.png
    └── GeminiGenerated-Pic-After.png
```

---

## Python Dependencies

The project requires the following packages (see `requirements.txt`):

| Package | Version | Purpose |
|---------|---------|---------|
| flask | >=3.0.0 | Web framework |
| flask-cors | >=4.0.0 | CORS support |
| opencv-python-headless | >=4.8.0 | Image processing |
| pillow | >=10.0.0 | Image manipulation |
| numpy | >=1.24.0 | Numerical operations |
| pymupdf | >=1.23.0 | PDF processing |
| easyocr | >=1.7.0 | OCR text detection |
| torch | >=2.0.0 | Deep learning (GPU) |
| torchvision | >=0.15.0 | Vision utilities |
| requests | >=2.31.0 | HTTP client |

---

## Docker Configuration

### Building Images Manually

```bash
# Build CPU version
docker build -f Docker/Ra-Puredoc/DockerfileCPU -t rakdemir/ra-puredoc-cpu .
docker build -f Docker/iopaint/DockerfileCPU -t rakdemir/iopaint-cpu .

# Build GPU version
docker build -f Docker/Ra-Puredoc/DockerfileGPU -t rakdemir/ra-puredoc-gpu .
docker build -f Docker/iopaint/DockerfileGPU -t rakdemir/iopaint-gpu .
```

### Docker Requirements

- Docker Desktop (Windows/Mac)
- Docker Engine (Linux)
- NVIDIA GPU + nvidia-docker (for GPU support)
- NVIDIA CUDA 12.1+ (for GPU Docker images)

---

## Git and Docker Ignore Files

### .gitignore

The project includes comprehensive git ignore rules for:
- Python cache and compiled files (`__pycache__/`, `*.pyc`, etc.)
- Virtual environments (`venv/`, `env/`)
- IDE files (`.vscode/`, `.idea/`)
- Testing artifacts (`.pytest_cache/`, `.coverage`)
- OS files (`.DS_Store`, `Thumbs.db`)
- Runtime outputs (`output/`, `*.log`)

### .dockerignore

Docker build context excludes:
- Git repository data (`.git/`)
- Python artifacts and virtual environments
- IDE and editor files
- Test and coverage files
- Large asset files
- Alternative Dockerfiles

---

## Troubleshooting

### Common Issues

#### IOPaint Server Not Connecting

1. Check if IOPaint container/service is running:
   ```bash
   docker-compose ps
   ```

2. Verify network connectivity:
   ```bash
   docker exec -it ra-puredoc-gpu ping iopaint-gpu
   ```

3. Check IOPaint URL in `.env` file

#### CUDA/GPU Not Available

1. Verify NVIDIA drivers:
   ```bash
   nvidia-smi
   ```

2. Check nvidia-docker installation:
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
   ```

3. Use CPU profile as fallback:
   ```bash
   docker-compose --profile cpu up -d
   ```

#### Port Conflicts

If port 5000 or 7860 is in use:
```bash
# Find process using port
netstat -ano | findstr :5000  # Windows
lsof -i :5000                 # Mac/Linux

# Or change port in .env
FLASK_PORT=5001
```

#### WSL2 GPU Issues on Windows

1. Verify WSL2 is running:
   ```bash
   wsl -l -v
   ```

2. Check NVIDIA drivers in WSL2:
   ```bash
   wsl -d Ubuntu
   nvidia-smi
   ```

3. Enable Docker GPU access in Docker Desktop:
   Settings → Resources → WSL Integration → Enable Ubuntu

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Author

**Recai Akdemir**

- Website: [https://artechnova.com/](https://artechnova.com/)
- LinkedIn: [https://www.linkedin.com/in/recai-a-00878b158/](https://www.linkedin.com/in/recai-a-00878b158/)
- GitHub: [https://github.com/recaiakdemir](https://github.com/recaiakdemir)

---

## Acknowledgments

- [LaMa](https://github.com/advimman/lama) - Large Mask Inpainting model
- [EasyOCR](https://github.com/JariedAI/EasyOCR) - OCR engine for text detection
- [IOPaint](https://github.com/Sanster/IOPaint) - AI-powered inpainting platform
- [Flask](https://flask.palletsprojects.com/) - Lightweight WSGI web application framework

---

## Support

For issues and feature requests, please open an issue on GitHub.
