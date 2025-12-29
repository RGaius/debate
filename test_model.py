import os
from agentscope.model import GeminiChatModel
from dotenv import load_dotenv

load_dotenv()

model = GeminiChatModel(
    model_name=os.environ.get("MODEL_NAME", "gemini-pro"),
    api_key=os.environ.get("API_KEY", ""),
    api_base=os.environ.get("BASE_URL", ""),
    stream=False,
)

print(f"Model type: {type(model)}")
try:
    res = model(messages=[{"role": "user", "content": "hi"}])
    print(f"Result type: {type(res)}")
    print(f"Result text: {res.text}")
except Exception as e:
    print(f"Error: {e}")
