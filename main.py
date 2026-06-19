from dotenv import load_dotenv
load_dotenv()

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from fastapi.middleware.cors import CORSMiddleware
import logging
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("Gateway")

# Initialize FastAPI
app = FastAPI(
    title="Unified AI Services Gateway",
    description="Proxies requests to multiple FastAPI services with CORS and trailing slash support.",
    version="1.2.0",
    redirect_slashes=False
)

# 1. Add CORS Middleware (MANDATORY) - Place immediately after app = FastAPI()
# NOTE: We MUST explicitly list origins when allow_credentials=True.
# A wildcard "*" is invalid with credentials and will be rejected by browsers.
ALLOWED_ORIGINS = ["https://nexivo-ai-navneetg050-1840s-projects.vercel.app" ,
"http://localhost:5173","*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. DO NOT use a custom @app.options handler here. 
# FastAPI's CORSMiddleware handles preflight (OPTIONS) requests automatically.
# Adding a custom handler can break the CORS preflight response.

# Internal service mapping
SERVICES = {
    "roadmap": "http://localhost:8001",
    "jobs": "http://localhost:8002",
    "quiz": "http://localhost:8003",
    "teacher": "http://localhost:8004",
    "flowchart": "http://localhost:8005",
    "api": "http://localhost:8005",          # alias → FlowChart service (router prefix is /api)
}

# Shared HTTPX client — must exceed the slowest backend timeout (roadmap: 120s LLM + overhead)
async_client = httpx.AsyncClient(timeout=600.0)

@app.on_event("shutdown")
async def shutdown_event():
    await async_client.aclose()

@app.api_route("/{service}/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def gateway_proxy(service: str, path: str, request: Request):
    """
    Gateway endpoint that proxies requests to internal services.
    - Path normalization
    - Forwarding of headers/params
    - Returns raw Response (CRITICAL for CORS/Media)
    """
    if service not in SERVICES:
        logger.warning(f"Service '{service}' not found in registry.")
        return Response(content=f"Service '{service}' not found", status_code=404)
    
    base_url = SERVICES[service]
    
    # Path normalization & trailing slash preservation
    clean_path = path.lstrip("/")
    target_url = f"{base_url}/{clean_path}"
    
    if request.url.path.endswith("/") and not target_url.endswith("/"):
        target_url += "/"
    elif not path and request.url.path.endswith("/") and not target_url.endswith("/"):
        target_url += "/"

    # Forward Query Parameters
    query_params = request.url.query
    if query_params:
        target_url += f"?{query_params}"
    
    logger.info(f"Incoming: {request.method} {request.url.path} -> Forwarding: {target_url}")
    
    start_time = time.time()
    
    try:
        # Prepare Headers (excluding Host)
        headers = {k: v for k, v in request.headers.items() if k.lower() != "host"}
        
        # Forward Request using httpx stream
        req = async_client.build_request(
            method=request.method,
            url=target_url,
            headers=headers,
            content=await request.body()
        )
        response = await async_client.send(req, stream=True)
        
        duration = time.time() - start_time
        logger.info(f"Response from {service}: {response.status_code} ({duration:.2f}s)")
        
        # 3. Fix Proxy Response — strip CORS headers from backend response
        #    because the gateway's own CORSMiddleware will add the correct ones.
        #    Duplicate Access-Control-Allow-Origin headers cause browsers to
        #    reject the response as a CORS error.
        CORS_HEADERS = {
            "access-control-allow-origin",
            "access-control-allow-methods",
            "access-control-allow-headers",
            "access-control-allow-credentials",
            "access-control-expose-headers",
            "access-control-max-age",
        }
        clean_headers = {
            k: v for k, v in response.headers.items()
            if k.lower() not in CORS_HEADERS
        }

        origin = request.headers.get("origin")
        
        res = StreamingResponse(
            response.aiter_raw(),
            status_code=response.status_code,
            headers=clean_headers,
            background=BackgroundTask(response.aclose)
        )

        if origin in ALLOWED_ORIGINS:
            res.headers["Access-Control-Allow-Origin"] = origin
            res.headers["Access-Control-Allow-Credentials"] = "true"
            res.headers["Access-Control-Allow-Methods"] = "*"
            res.headers["Access-Control-Allow-Headers"] = "*"
            res.headers["Vary"] = "Origin"

        return res
            
        
    except httpx.ConnectError:
        logger.error(f"Failed to connect to service {service} at {base_url}")
        return Response(content=f"Error: Service {service} is offline", status_code=503)
    except httpx.TimeoutException:
        logger.error(f"Timeout while proxying to {service}")
        return Response(content=f"Error: Service {service} timed out", status_code=504)
    except Exception as e:
        logger.error(f"Unexpected gateway error: {str(e)}")
        return Response(content=f"Gateway Error: {str(e)}", status_code=500)

@app.get("/health")
async def root_health():
    return {
        "gateway": "online",
        "registry": SERVICES,
        "cors": "enabled",
        "options_handler": "active"
    }

if __name__ == "__main__":
    logger.info("🚀 Unified Gateway starting on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
