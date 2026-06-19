# NEXIVO AI Backend

This repository contains the backend orchestration for multiple AI-powered services. The services are exposed through a unified API Gateway.

## Project Structure

- `main.py` -> **API Gateway** (Runs on Port 8000)
- `run_all.ps1` -> **Automation Script** for launching all backend services locally.
- `shared/` -> Shared components (e.g., `llm_provider.py` which provides Bedrock LLM functionality).
- `ai-curriculum-roadmap-generator/` -> Roadmap Generation Service (Port 8001 / Conda Env: `roadmap`)
- `AI-Job-Finding-Assistant/` -> Job Search Assistant Service (Port 8002 / Conda Env: `jobs`)
- `AI_powered_Quiz/` -> AI Quiz Generator Service (Port 8003 / Conda Env: `quiz service`)
- `Virtual Teacher_correct/.../backend/` -> Virtual Teacher Service (Port 8004 / Conda Env: `teacher`)
- `FlowChart_to_code/` -> Flowchart to Code Service (Conda Env configured separately if applicable)

## Prerequisites

1. **Python 3.8+**
2. **Conda** (Miniconda/Anaconda)
3. **PowerShell** (for Windows users using the `run_all.ps1` script)

## Setup Instructions

### 1. Environment Variables Configuration

For security reasons, `.env` files are not tracked by Git. You must create your own `.env` files based on the provided `.env.example` templates in each service directory.

Navigate to the project root and each sub-directory, copy the `.env.example` file, and rename it to `.env`:

* **Root Directory**
  ```bash
  cp .env.example .env
  ```
  Fill in your AWS, LLM configs, etc.

* **AI-Job-Finding-Assistant**
  ```bash
  cd AI-Job-Finding-Assistant
  cp .env.example .env
  ```
  Fill in your Google API Key, Adzuna API details, and RapidAPI Key.

* **FlowChart_to_code**
  ```bash
  cd FlowChart_to_code
  cp .env.example .env
  ```
  Fill in your AWS keys.

* **Other Services** (Quiz & Curriculum)
  These usually rely on the root `.env` or shared configurations, but you can copy their `.env.example` to `.env` as well if they exist.

### 2. Conda Environments

The automated orchestration relies on specific Conda environments for each service. Ensure you have the following environments set up and their respective dependencies installed. You can create them using:

```bash
conda create -n roadmap python=3.9
conda create -n jobs python=3.9
conda create -n "quiz service" python=3.9
conda create -n teacher python=3.9
```

*(Make sure to install each project's requirements via `pip install -r requirements.txt` after activating the specific environment).*

## Running the Application Locally

### Method 1: Using the Orchestration Script (Windows PowerShell)

We provide a PowerShell script to automatically spawn all sub-services in their respective Conda environments and ports.

1. Open a PowerShell terminal in the root directory and run:
   ```powershell
   .\run_all.ps1
   ```
   This will open 4 separate windows, activating the appropriate Conda environment and starting the service on its assigned port.

2. Start the API Gateway:
   In your main terminal, run:
   ```powershell
   python main.py
   ```
   The Gateway will now be listening on **http://localhost:8000**.

### Method 2: Manual Startup

If you are not on Windows or prefer manual startup, you will need to open separate terminal windows for each service, activate the correct conda environment, and run their respective backend application (usually via `uvicorn` or `python main.py`). 

## API Gateway Routing

Once everything is running, you can access the microservices via the Gateway on port `8000`:

| Service | Gateway Route | Internal Route |
| :--- | :--- | :--- |
| **Roadmap** | `http://localhost:8000/roadmap/...` | `http://localhost:8001/...` |
| **Jobs** | `http://localhost:8000/jobs/...` | `http://localhost:8002/...` |
| **Quiz** | `http://localhost:8000/quiz/...` | `http://localhost:8003/...` |
| **Teacher** | `http://localhost:8000/teacher/...` | `http://localhost:8004/...` |

### Examples:
- **Generate Roadmap**: `POST http://localhost:8000/roadmap/generate`
- **Find Jobs**: `POST http://localhost:8000/jobs/find-jobs`
- **Quiz Health Check**: `GET http://localhost:8000/quiz/health`

## Troubleshooting

- **Conda Errors**: Ensure Conda is correctly added to your system's PATH.
- **Port Conflicts**: Ensure ports `8000-8004` are completely free.
- **Dependency Issues (Gateway)**: The Gateway uses `httpx`. You might need to `pip install httpx fastapi uvicorn` on the root environment before running `main.py`.

## Architecture :

![alt text](image.png)