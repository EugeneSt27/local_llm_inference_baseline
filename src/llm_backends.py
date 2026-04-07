import json
from abc import ABC, abstractmethod
from typing import List, Any
from tqdm import tqdm

class BaseBackend(ABC):
    @abstractmethod
    def generate_batch(self, prompts: List[str], json_schema: dict, system_prompt: str, **kwargs) -> List[str]:
        """
        Takes a list of string prompts and a JSON schema. Returns a list of generated string outputs.
        """
        pass

class vLLMBackend(BaseBackend):
    def __init__(self, model_name: str, gpu_type: str = "auto", tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.85, max_model_len: int = 4096):
        try:
            from vllm import LLM
        except ImportError:
            raise ImportError("Please install vllm: pip install -r requirements_vllm.txt")
            
        kwargs = {
            "model": model_name,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "trust_remote_code": True
        }
        
        if gpu_type.lower() in ["v100", "v100s", "tesla_v100", "tesla"]:
            kwargs["dtype"] = "float16"
            kwargs["enforce_eager"] = True
            
        self.llm = LLM(**kwargs)
        
    def generate_batch(self, prompts: List[str], json_schema: dict, system_prompt: str, max_tokens: int = 300, temperature: float = 0.1, **kwargs) -> List[str]:
        from vllm import SamplingParams
        
        sampling_kwargs = {
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        if json_schema:
            try:
                # В новых версиях (vllm >= 0.6) JSON схема передается через GuidedDecodingParams
                from vllm.sampling_params import GuidedDecodingParams
                sampling_kwargs["guided_decoding"] = GuidedDecodingParams(json=json.dumps(json_schema))
            except ImportError:
                # В старых версиях передается напрямую "guided_json"
                sampling_kwargs["guided_json"] = json.dumps(json_schema)
                
        sampling_params = SamplingParams(**sampling_kwargs)
        
        conversations = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p}
            ]
            for p in prompts
        ]
        
        outputs = self.llm.chat(messages=conversations, sampling_params=sampling_params, use_tqdm=True)
        return [out.outputs[0].text for out in outputs]

class SGLangBackend(BaseBackend):
    def __init__(self, model_name: str, tensor_parallel_size: int = 1, gpu_type: str = "auto", **kwargs):
        try:
            import sglang as sgl
        except ImportError:
            raise ImportError("Please install sglang: pip install -r requirements_sglang.txt")
            
        engine_kwargs = {
            "model_path": model_name,
            "tp_size": tensor_parallel_size,
        }
        if gpu_type.lower() in ["v100", "v100s", "tesla_v100", "tesla"]:
            engine_kwargs["disable_cuda_graph"] = True # Иногда помогает на старых картах в sglang
            
        self.engine = sgl.Engine(**engine_kwargs)

    def generate_batch(self, prompts: List[str], json_schema: dict, system_prompt: str, max_tokens: int = 300, temperature: float = 0.1, **kwargs) -> List[str]:
        conversations = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p}
            ]
            for p in prompts
        ]
        
        sampling_params = {"max_new_tokens": max_tokens, "temperature": temperature}
        if json_schema:
            sampling_params["json_schema"] = json.dumps(json_schema)
            
        # sglang Engine can process batches of conversations directly
        outputs = self.engine.chat(conversations, sampling_params=sampling_params)
        
        # sglang returns a list of dictionaries with 'text'
        return [out["text"] for out in outputs]

class OllamaBackend(BaseBackend):
    def __init__(self, model_name: str, host: str = "http://localhost:11434", **kwargs):
        try:
            import ollama
        except ImportError:
            raise ImportError("Please install ollama: pip install -r requirements_ollama.txt")
            
        self.model_name = model_name
        self.client = ollama.Client(host=host)

    def generate_batch(self, prompts: List[str], json_schema: dict, system_prompt: str, max_tokens: int = 300, temperature: float = 0.1, **kwargs) -> List[str]:
        responses = []
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        
        # Ollama doesnt have parallel sync batch generation in pure python interface, we iterate sequentially
        for p in tqdm(prompts, desc="Ollama Generating"):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p}
            ]
            
            # format argument accepts a valid Pydantic schema dict in newer versions of Ollama
            format_schema = json_schema if json_schema else "" 
            
            res = self.client.chat(model=self.model_name, messages=messages, format=format_schema, options=options)
            responses.append(res['message']['content'])
            
        return responses
