from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List
import ctypes
import platform
from PIL import Image

def is_cuda_runtime_available() -> bool:
    """
    Checks if the CUDA Runtime library (libcudart) is loadable.
    Zero dependencies (no PyTorch, no subprocess).
    """
    system = platform.system()
    try:
        if system == "Linux":
            ctypes.cdll.LoadLibrary("libcudart.so")
        elif system == "Windows":

            ctypes.windll.LoadLibrary("cudart64_12.dll")
        else:
            print("CUDA Runtime library not found. Defaulting to CPU.")
            return False
            
        print("CUDA Runtime library found.")
        return True
    except OSError:
        print("Error while checking CUDA Runtime availability. Defaulting to CPU.")
        return False
    
@dataclass
class BaseModel(ABC):
    model_id: str
    device: str = field(default_factory=lambda: "cuda" if is_cuda_runtime_available() else "cpu")

    def __post_init__(self):
        self.load_model()

    @abstractmethod
    def load_model(self):
        """Loads the model weights."""
        pass

    @abstractmethod
    def describe_sequence(self, frames: List[Image.Image], prompt: str) -> str:
        """
        Runs inference on a SEQUENCE of images (Video Clip).
        :param frames: List of PIL Images (e.g., [t-4, t-3, t-2, t-1, t0])
        :param prompt: The question (e.g., "Describe the safety incident.")
        :return: String description
        """
        pass