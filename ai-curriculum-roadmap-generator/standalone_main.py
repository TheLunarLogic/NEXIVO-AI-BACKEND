from fastapi import FastAPI
from roadmap_router import router
import uvicorn

app = FastAPI(
    title="Roadmap Generator Service",
    description="Standalone Roadmap Generator Service",
    version="1.0.0"
)

# Include the router we created earlier
app.include_router(router)

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "Roadmap Generator"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
