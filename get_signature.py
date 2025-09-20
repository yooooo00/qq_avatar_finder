import requests
import hashlib

url = "https://q1.qlogo.cn/g?b=qq&nk=100&s=640"
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}
response = requests.get(url, headers=headers)
if response.status_code == 200:
    content = response.content
    size = len(content)
    hash_sha256 = hashlib.sha256(content).hexdigest()
    print(f"Avatar signature for 100: (size={size}, hash='{hash_sha256}')")
else:
    print("Failed to download avatar.")