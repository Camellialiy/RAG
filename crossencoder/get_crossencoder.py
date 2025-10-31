import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from sentence_transformers import CrossEncoder
from huggingface_hub import configure_http_backend

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  
os.environ["HUGGINGFACE_HUB_CACHE"] = "/root/project_v2/model"

def get_crossencoder(model_name: str, env_file: str=None):
    if model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2":
        return CrossEncoder("/root/project_v2/model/ms-marco-MiniLM-L6-v2")
    else:
        raise ValueError(f"model {model_name} not support ")
