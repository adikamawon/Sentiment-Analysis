import requests

# Test if Flask app is running
try:
    response = requests.get('http://127.0.0.1:5500/')
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text[:200]}...")
    print("✓ Flask app is running")
except Exception as e:
    print(f"✗ Flask app is not responding: {e}")

# Test analyze endpoint with a simple request
try:
    response = requests.post('http://127.0.0.1:5500/analyze')
    print(f"Analyze endpoint status: {response.status_code}")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"✗ Analyze endpoint error: {e}")