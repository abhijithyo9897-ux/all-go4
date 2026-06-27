import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient
from server import app

client = TestClient(app)

def test_fracture_protocol():
    print("="*50)
    print(" TESTING FRACTURE & ROUTE PROTOCOL ")
    print("="*50)
    
    # We simulate being Node 1 with peers defined
    os.environ["NODE_ID"] = "1"
    os.environ["PEER_NODES"] = "node-2,node-3"
    
    payload = {
        "tokens": ["a", "i"],
        "seed_id": 101
    }
    
    print("[*] Node 1 API Gateway receiving payload...")
    response = client.post("/api/engine/compile", json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print("[+] SUCCESS (200 OK)")
        print(f"    - Input: {data['input_tokens']}")
        print(f"    - Vyakarana Output: {data['vyakarana_parsed_tokens']}")
        print(f"    - Mesh Status: {data['mesh_status']}")
        
        # Because testclient does not actually spin up node-2 and node-3,
        # httpx will raise a ConnectError. The exception should be caught
        # and reported in mesh_status as a fan_out_error.
        if data['mesh_status'] == "secured_on_0_peers":
            print("[+] Fracture logic executed successfully. Fan-out attempted but peers not live (Expected in unit test).")
        else:
            print("[-] Unexpected mesh status:", data['mesh_status'])
            
    else:
        print("[-] FAILED")
        print(response.text)

if __name__ == "__main__":
    test_fracture_protocol()
