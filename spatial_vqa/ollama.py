import base64
import json
from urllib.request import ProxyHandler, Request, build_opener


class OllamaPredictor:
    digests = {
        "qwen3.5:4b": "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04",
        "qwen3.5:9b": "6488c96fa5faab64bb65cbd30d4289e20e6130ef535a93ef9a49f42eda893ea7",
    }

    def __init__(self, model):
        self.model = model
        self.client = build_opener(ProxyHandler({}))
        installed = self.request("/api/tags")["models"]
        digest = next((row["digest"] for row in installed if row["name"] == model), None)
        if digest != self.digests[model]:
            raise ValueError(f"Install the benchmarked Ollama build of {model}; expected digest {self.digests[model]}")

    def request(self, route, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request("http://127.0.0.1:11434" + route, data=data, headers={"Content-Type": "application/json"})
        with self.client.open(request, timeout=900) as response:
            return json.load(response)

    def generate(self, image, prompt, max_tokens=64):
        encoded = base64.b64encode(image.read_bytes()).decode("ascii")
        response = self.request("/api/chat", {
            "model": self.model, "stream": False, "think": False, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt, "images": [encoded]}],
            "options": {"temperature": 0, "seed": 17, "num_predict": max_tokens, "num_ctx": 8192,
                        "presence_penalty": 0, "repeat_penalty": 1, "top_k": 20, "top_p": 1, "min_p": 0},
        })
        if response.get("prompt_eval_count", 0) + max_tokens > 8192:
            raise ValueError("Input exceeds the benchmark context limit")
        message = response["message"]
        content = message["content"].strip()
        valid = bool(content and response.get("done") and response.get("done_reason") == "stop"
                     and not message.get("thinking") and not message.get("tool_calls"))
        return content, valid
