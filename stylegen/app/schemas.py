from pydantic import BaseModel
class GenerateRequest(BaseModel):
    prompt: str
    style: str
    resolution: int
    seed: int
    truncation: float=0.7