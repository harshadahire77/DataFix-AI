from config import get_llm
import os

print("Starting DataFix AI...")
print("Model:", os.getenv("GEMINI_MODEL"))

llm = get_llm()

response = llm.invoke(
    "Explain Agentic AI in two sentences."
)

print("\nAI Response:")

if isinstance(response.content, str):
    print(response.content)
else:
    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block.get("text", ""))