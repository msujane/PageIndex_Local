"""
Quick connectivity test for your Azure OpenAI endpoint.
Run this before processing documents to verify your LLM setup works.

Usage:
    python test_connection.py
"""

import os
import sys
from dotenv import load_dotenv
load_dotenv()

import litellm


def test_connection():
    print("=" * 60)
    print("  PageIndex Local - Connection Test")
    print("=" * 60)

    # Check env vars
    api_key = os.getenv("AZURE_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("CHATGPT_API_KEY")
    api_base = os.getenv("AZURE_API_BASE") or os.getenv("OPENAI_API_BASE")
    
    print(f"\n  API Key:    {'[SET]' if api_key else '[MISSING]'}")
    print(f"  API Base:   {api_base or '[NOT SET - using default]'}")

    if not api_key:
        print("\n  ERROR: No API key found. Check your .env file.")
        sys.exit(1)

    # Load model from config
    from pageindex.utils import ConfigLoader
    opt = ConfigLoader().load()
    model = opt.model
    print(f"  Model:      {model}")
    
    # Test a simple completion
    print(f"\n  Testing LLM completion...")
    litellm.drop_params = True
    
    try:
        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: CONNECTION_OK"}],
            temperature=0,
            max_tokens=20,
        )
        content = response.choices[0].message.content.strip()
        print(f"  Response:   {content}")
        
        if "CONNECTION_OK" in content.upper().replace(" ", "_"):
            print(f"\n  [PASS] Connection successful!")
        else:
            print(f"\n  [PASS] Got a response (content may vary by model).")
        
        # Print model info from response
        if hasattr(response, 'model'):
            print(f"  Model used: {response.model}")
        if hasattr(response, 'usage') and response.usage:
            print(f"  Tokens:     {response.usage.prompt_tokens} prompt + {response.usage.completion_tokens} completion")
        
        print()
        return True

    except Exception as e:
        print(f"\n  [FAIL] Connection failed!")
        print(f"  Error: {e}")
        print()
        print("  Troubleshooting:")
        print("  1. Check your API key in .env")
        print("  2. Check your endpoint URL in .env (OPENAI_API_BASE)")
        print("  3. Verify the model/deployment name in pageindex/config.yaml")
        print("  4. Ensure your Azure deployment is active and accessible")
        print()
        return False


if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)
