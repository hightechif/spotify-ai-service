import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

hf_token = os.environ.get("HF_TOKEN")
if not hf_token or hf_token == "your_huggingface_token_here":
    print("Error: HF_TOKEN is not set or is still the placeholder in .env.", file=sys.stderr)
    print("Please set your Hugging Face User Access Token (e.g., hf_...) in .env or as an environment variable.", file=sys.stderr)
    sys.exit(1)

base_url = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
model = os.getenv("HF_MODEL", "Qwen/Qwen3.8-27B:ovhcloud")

print(f"Connecting to Hugging Face router at: {base_url}")
print(f"Using model: {model}")

client = OpenAI(
    base_url=base_url,
    api_key=hf_token,
)

try:
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Describe this image in one sentence."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg"
                        }
                    }
                ]
            }
        ],
    )

    print("\nResult from Qwen remote inference:")
    print(completion.choices[0].message)
    print("\nContent:")
    print(completion.choices[0].message.content)
except Exception as e:
    print(f"\nInference failed: {e}", file=sys.stderr)
    sys.exit(1)
