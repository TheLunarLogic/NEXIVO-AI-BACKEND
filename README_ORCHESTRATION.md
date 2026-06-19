# 🚀 Multi-Environment Orchestration Guide

This project is now configured to run four backend services simultaneously, each in its own dedicated Conda environment.

## Folder Structure

- `main.py` (Root) -> **API Gateway** (Port 8000)
- `run_all.ps1` -> **Automation Script**
- `ai-curriculum-roadmap-generator/` -> (Port 8001 / Env: `roadmap`)
- `AI-Job-Finding-Assistant/` -> (Port 8002 / Env: `jobs`)
- `AI_powered_Quiz/` -> (Port 8003 / Env: `quiz service`)
- `Virtual Teacher/.../backend/` -> (Port 8004 / Env: `teacher`)

---

## 🛠️ How to Run Everything (One Step)

### 1. Launch All Services
Open a PowerShell terminal in the root directory and run:

```powershell
.\run_all.ps1
```

This will:
- Open 4 separate windows.
- Activate the correct Conda environment for each.
- Start each service on its assigned port.

### 2. Start the Gateway
In your main terminal, start the root Gateway:

```powershell
python main.py
```

The Gateway is now listening on **http://localhost:8000**.

---

## 🛰️ Accessing the Services via Gateway

You can now use a single port to access all services:

| Service | Gateway URL | Internal URL |
| :--- | :--- | :--- |
| **Roadmap** | `http://localhost:8000/roadmap/...` | `http://localhost:8001/...` |
| **Jobs** | `http://localhost:8000/jobs/...` | `http://localhost:8002/...` |
| **Quiz** | `http://localhost:8000/quiz/...` | `http://localhost:8003/...` |
| **Teacher** | `http://localhost:8000/teacher/...` | `http://localhost:8004/...` |

### Examples:
- **Quiz Health**: `GET http://localhost:8000/quiz/health`
- **Generate Roadmap**: `POST http://localhost:8000/roadmap/generate`
- **Job Search**: `POST http://localhost:8000/jobs/find-jobs`

---

## 💡 Troubleshooting
- **Conda Errors**: Ensure Conda is in your System PATH.
- **Port Conflicts**: Ensure ports 8000-8004 are not in use by other applications.
- **Environment Names**: If you renamed your environments, update the names in `run_all.ps1`.
- **Dependencies**: The Gateway requires `httpx`. Install it if needed: `pip install httpx`.
