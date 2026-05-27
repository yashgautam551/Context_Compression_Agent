"""
check_key.py  –  Run this BEFORE chat.py to verify your API key works.

Usage:
    python check_key.py
"""
import os, sys
from dotenv import load_dotenv
load_dotenv()

print("=" * 52)
print("  API KEY CHECKER")
print("=" * 52)

provider = os.getenv("AI_PROVIDER", "groq").lower()
groq_key  = os.getenv("GROQ_API_KEY", "")
oai_key   = os.getenv("OPENAI_API_KEY", "")

print(f"\n  Provider set in .env : {provider.upper()}")

# Check .env file exists
if not os.path.exists(".env"):
    print("\n  ✗  .env file NOT FOUND")
    print("     Fix: copy .env.template → .env")
    print("     Windows:  copy .env.template .env")
    print("     Mac/Linux: cp .env.template .env")
    print("     Then add your API key inside .env")
    sys.exit(1)
else:
    print("  ✓  .env file found")

if provider == "groq":
    key = groq_key
    if not key or key == "your_groq_key_here":
        print("\n  ✗  GROQ_API_KEY is missing or still placeholder")
        print("\n  How to get a FREE Groq key (takes 2 minutes):")
        print("  1. Open  https://console.groq.com")
        print("  2. Sign up / Log in")
        print("  3. Click  API Keys  in the left sidebar")
        print("  4. Click  Create API Key")
        print("  5. Copy the key (starts with  gsk_...)")
        print("  6. Open your .env file")
        print("  7. Replace  your_groq_key_here  with the key")
        print("  8. Save .env and run  python check_key.py  again")
        sys.exit(1)
    
    if not key.startswith("gsk_"):
        print(f"\n  ⚠  Key doesn't start with 'gsk_' — might be wrong")
        print(f"     Your key starts with: {key[:8]}...")
        print("     Groq keys always start with  gsk_")
    else:
        print(f"  ✓  Key format looks correct (gsk_...{key[-4:]})")

    # Live test
    print("\n  Testing key with a real API call...")
    try:
        from groq import Groq
        client = Groq(api_key=key)
        resp = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[{"role": "user", "content": "Reply with exactly: KEY_OK"}],
            max_tokens=10,
        )
        reply = resp.choices[0].message.content.strip()
        if "KEY_OK" in reply or len(reply) > 0:
            print("  ✓  API call succeeded!")
            print(f"     Model reply: {reply}")
            print("\n  ✅  Everything is working. Run:  python chat.py")
        else:
            print(f"  ⚠  Unexpected reply: {reply}")
    except Exception as e:
        err = str(e)
        print(f"\n  ✗  API call failed: {err[:120]}")
        if "401" in err or "invalid_api_key" in err:
            print("\n  The key is INVALID. Steps to fix:")
            print("  1. Go to  https://console.groq.com/keys")
            print("  2. Delete the old key")
            print("  3. Create a NEW key")
            print("  4. Copy the full key starting with  gsk_")
            print("  5. Paste it in .env  replacing the old value")
            print("  6. Make sure there are NO spaces around the =")
            print("     Correct:   GROQ_API_KEY=gsk_abc123...")
            print("     Wrong:     GROQ_API_KEY = gsk_abc123...")
        elif "429" in err or "rate" in err.lower():
            print("\n  Rate limited — key works but you hit the free limit.")
            print("  Wait 60 seconds and try again.")
        sys.exit(1)

elif provider == "openai":
    key = oai_key
    if not key or key == "your_openai_key_here":
        print("\n  ✗  OPENAI_API_KEY is missing or still placeholder")
        print("     Get a key at: https://platform.openai.com/api-keys")
        sys.exit(1)
    print(f"  ✓  Key found (sk-...{key[-4:]})")
    print("\n  Testing key...")
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": "Reply with exactly: KEY_OK"}],
            max_tokens=10,
        )
        reply = resp.choices[0].message.content.strip()
        print(f"  ✓  API call succeeded! Reply: {reply}")
        print("\n  ✅  Everything is working. Run:  python chat.py")
    except Exception as e:
        print(f"\n  ✗  API call failed: {str(e)[:120]}")
        sys.exit(1)

print("=" * 52)
