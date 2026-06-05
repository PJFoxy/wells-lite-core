# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Phillip Fox
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""chat_client.py"""
import asyncio
import websockets
import sys

# Update this if your FastAPI WebSocket route is named something else
# (e.g., /chat instead of /ws)
WS_URI = "ws://127.0.0.1:8000/ws/generate"

async def chat_loop():
    print(f"🌌 Establishing Spacetime Link to {WS_URI}...")
    
    try:
        # Open the persistent connection to the local singularity
        async with websockets.connect(WS_URI) as websocket:
            print("✅ Link Established. Event Horizon is listening.")
            print("   (type 'exit' or 'quit' to collapse the connection)\n")

            while True:
                # 1. Gather user telemetry
                prompt = input("\n🧑‍🚀 You: ")
                if prompt.strip().lower() in ['exit', 'quit']:
                    print("⚫ Collapsing connection. Safe travels.")
                    break
                if not prompt.strip():
                    continue

                # 2. Transmit into the black hole
                await websocket.send(prompt)

                # 3. Catch the Hawking radiation (streaming response)
                print("🌌 Singularity: ", end="", flush=True)
                
                while True:
                    try:
                        response = await websocket.recv()
                        # Check for your server's end-of-stream marker
                        if "[TRANSMISSION COMPLETE]" in response:  # matches fastapi_server.TRANSMISSION_COMPLETE
                            break
                        # Print each token exactly as it arrives without adding newlines
                        print(response, end="", flush=True)
                    except websockets.exceptions.ConnectionClosed:
                        print("\n⚠️ Connection lost to the server.")
                        break
    
    except ConnectionRefusedError:
        print("\n❌ Connection refused. Is the Uvicorn server running in Terminal 1?")
    except Exception as e:
        print(f"\n⚠️ Unexpected anomaly: {e}")

if __name__ == "__main__":
    try:
        # Run the async loop
        asyncio.run(chat_loop())
    except KeyboardInterrupt:
        print("\n⚫ Client terminated via keyboard interrupt.")
        sys.exit(0)
