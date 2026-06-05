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

# Load Testing Suite for Wells-Lite GWP Engine Integration
# GWP stands for Geodesic Wavefront Propagation.

import asyncio
import time
import sys
import numpy as np
import websockets

WS_URI = "ws://127.0.0.1:8000/ws/generate"
TRANSMISSION_COMPLETE = "[TRANSMISSION COMPLETE]"

class ClientMetrics:
    def __init__(self, client_id: int):
        self.client_id = client_id
        self.token_latencies = []
        self.start_time = 0.0
        self.end_time = 0.0
        self.total_tokens = 0
        self.error_occurred = False

async def launch_space_link(client_id: int, prompt: str, metrics: ClientMetrics):
    """Simulates an active client connection feeding prompt telemetry into the event horizon server."""
    try:
        async with websockets.connect(WS_URI) as websocket:
            metrics.start_time = time.perf_counter()
            
            # Transmit prompt telemetry into the server
            await websocket.send(prompt)
            
            last_token_time = time.perf_counter()
            
            while True:
                try:
                    response = await websocket.recv()
                    current_time = time.perf_counter()
                    
                    if TRANSMISSION_COMPLETE in response:
                        break
                    
                    # Track individual chunk delivery delta (Hawking radiation latency)
                    latency = (current_time - last_token_time) * 1000  # ms
                    metrics.token_latencies.append(latency)
                    metrics.total_tokens += 1
                    last_token_time = current_time
                    
                except websockets.exceptions.ConnectionClosed:
                    break
            
            metrics.end_time = time.perf_counter()
            
    except Exception as e:
        print(f"\n⚠️ [Link-{client_id:02d} Anomaly]: {e}")
        metrics.error_occurred = True

async def run_load_test(concurrency: int, prompt: str):
    print(f"🌌 Initializing GWP Load Test | Target: {WS_URI}")
    print(f"📡 Launching {concurrency} Concurrent Spacetime Orbits...")
    print("-" * 65)
    
    metrics_registry = [ClientMetrics(i) for i in range(concurrency)]
    tasks = [launch_space_link(i, prompt, metrics_registry[i]) for i in range(concurrency)]
    
    global_start = time.perf_counter()
    await asyncio.gather(*tasks)
    global_end = time.perf_counter()
    
    total_duration = global_end - global_start
    valid_metrics = [m for m in metrics_registry if m.total_tokens > 0]
    
    if not valid_metrics:
        print("❌ Load test yielded no processed tokens. Ensure the server is active.")
        return
    
    print("\n" + "="*25 + " PERFORMANCE SUMMARY " + "="*25)
    all_latencies = []
    total_tokens_processed = 0
    
    for m in valid_metrics:
        all_latencies.extend(m.token_latencies)
        total_tokens_processed += m.total_tokens
        client_duration = m.end_time - m.start_time
        client_tps = m.total_tokens / client_duration if client_duration > 0 else 0
        print(f"👤 Link-{m.client_id:02d} | Chunks: {m.total_tokens:<4} | Duration: {client_duration:.2f}s | Speed: {client_tps:.2f} TPS")
    
    print("-" * 65)
    print(f"📈 Aggregate Server Throughput: {total_tokens_processed / total_duration:.2f} Tokens/Second (Total)")
    print(f"⏱️ Wall-Clock Execution Time:   {total_duration:.2f} seconds")
    print(f"🧮 Total Combined Tokens:       {total_tokens_processed}")
    
    if all_latencies:
        print("\n⏱️ Per-Token Latency Distribution:")
        print(f"  🔹 Min Latency:  {np.min(all_latencies):.2f} ms")
        print(f"  🔹 Median (p50): {np.median(all_latencies):.2f} ms")
        print(f"  🔹 p95 Latency:  {np.percentile(all_latencies, 95):.2f} ms")
        print(f"  🔹 Max Latency:  {np.max(all_latencies):.2f} ms")
    print("=" * 69)

if __name__ == "__main__":
    CONCURRENCY_LEVEL = 3  # Default scaling configuration
    TEST_PROMPT = "Execute metric field propagation analysis across the event horizon boundary."
    
    if len(sys.argv) > 1:
        CONCURRENCY_LEVEL = int(sys.argv[1])
        
    asyncio.run(run_load_test(CONCURRENCY_LEVEL, TEST_PROMPT))
