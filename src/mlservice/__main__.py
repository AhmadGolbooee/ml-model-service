"""`python -m mlservice` runs the API with uvicorn."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("mlservice.app:app", host="0.0.0.0", port=8000, reload=False)
