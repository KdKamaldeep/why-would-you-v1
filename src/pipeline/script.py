import json, os, urllib.request
from .models import Scene, Storyboard

PROMPT = """Create a suspenseful 45-second vertical facts video storyboard.
Return JSON only: {{"hook": "...", "scenes": [{{"title":"...","narration":"...","visual_prompt":"..."}}]}}
Exactly 5 scenes, payoff in last scene, no invented statistics. Topic: {topic}"""

def _parse(topic: str, text: str) -> Storyboard:
    text = text.strip().removeprefix("```json").removesuffix("```").strip()
    data = json.loads(text)
    return Storyboard(topic, data["hook"],
        [Scene(s["title"], s["narration"], s["visual_prompt"]) for s in data["scenes"]])

class TemplateScriptProvider:
    """Offline fallback. No API, no cost."""
    def generate(self, topic: str) -> Storyboard:
        beats = [("WAIT FOR IT", f"Here is something strange about {topic}."),
                 ("THE SETUP", "Most people never notice the clue hiding in plain sight."),
                 ("THE TWIST", "The real explanation is more surprising than the myth."),
                 ("WHY IT MATTERS", "Once you see it, you cannot unsee it."),
                 ("THE PAYOFF", "That is why this fact stays with you. Follow for more.")]
        return Storyboard(topic, beats[0][1],
            [Scene(t, n, f"Cinematic vertical scene about {topic}, {t.lower()}, suspenseful light")
             for t, n in beats])

class GeminiScriptProvider:
    """Optional free-tier Gemini. Key only from GEMINI_API_KEY env."""
    def __init__(self, model: str): self.model = model
    def generate(self, topic: str) -> Storyboard:
        key = os.environ["GEMINI_API_KEY"]
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            data=json.dumps({"contents": [{"parts": [{"text": PROMPT.format(topic=topic)}]}]}).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        return _parse(topic, data["candidates"][0]["content"]["parts"][0]["text"])

class OllamaScriptProvider:
    """Optional local Ollama. Fully offline after model pull."""
    def __init__(self, model: str, url: str): self.model, self.url = model, url.rstrip("/")
    def generate(self, topic: str) -> Storyboard:
        req = urllib.request.Request(f"{self.url}/api/generate",
            data=json.dumps({"model": self.model, "stream": False,
                             "prompt": PROMPT.format(topic=topic)}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return _parse(topic, json.load(r)["response"])

def script_provider(settings):
    return {"gemini": lambda: GeminiScriptProvider(settings.gemini_model),
            "ollama": lambda: OllamaScriptProvider(settings.ollama_model, settings.ollama_url),
            }.get(settings.script_provider, TemplateScriptProvider)()
