from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.schemas import GenerateRequest
from app.dependencies import get_gan_engine,GanEngine
from fastapi import Request, Depends
app = FastAPI(title="GAN Image Generator", description="Generate images using a pre-trained GAN model.", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")
@app.get("/")
def read_root(request: Request):
    """renders the dashboard page"""
    return templates.TemplateResponse("index.html", {"request": request})
@app.post("/generate-image/")
def generate_image(request: GenerateRequest, gan_engine: GanEngine = Depends(get_gan_engine )):
    image_url = gan_engine.generate_image(seed=request.seed, truncation=request.truncation)
    if image_url:
        return {"image_url": image_url}
    else:
        return {"error": "Image generation failed."}
    return{
        "status": "success",
        "seed": request.seed,
        "image_url": image_url,
        "mode" : gan_engine.mode     
    }