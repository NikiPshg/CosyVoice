import asyncio
import websockets
import json
import base64
import argparse
import time
import sys
import os
import wave 

import random
random.seed(42)
 
class CosyVoiceStreamingClient:
    def __init__(self, host, port, voice_id, sample_rate=24000, save_path=None):
        self.url = f"ws://{host}:{port}/v1/text-to-speech/{voice_id}/stream-input"
        self.sample_rate = sample_rate
        self.save_path = save_path
        self.audio_buffer = bytearray()
        self.p = None
        self.stream = None
        
        # Metrics
        self.start_time = 0
        self.metrics = {"ttft": 0, "packages": 0}
        
        # --- JITTER METRICS ---
        self.last_audio_end_time = 0  # When the previous audio chunk finished playing (simulation)
        self.current_audio_time = 0   # Current accumulated audio duration in seconds
        self.network_receive_times = [] # List of (timestamp, duration) for each chunk
        
        # --- DEBUG SETUP ---
        self.debug_dir = "debug_chunks"
        os.makedirs(self.debug_dir, exist_ok=True)
        for f in os.listdir(self.debug_dir):
            if f.endswith(".wav"):
                os.remove(os.path.join(self.debug_dir, f))
        print(f"[Debug] Individual chunks will be saved to: {os.path.abspath(self.debug_dir)}")

    async def sender(self, ws, text_iterator):
        """Sends text chunks to the proxy server."""
        print(f"[Sender] Starting text stream...")
        
        self.start_time = time.time()
        for chunk in text_iterator:
            msg = {
                "text": chunk,
                "topK": 50,
                "topP": 0.8,
                "temperature": 0.8,
                "repetitionPenalty": 1.2,
                "speed": 1.0
            }
            print(f"[Sender] >> '{chunk}'")
            await ws.send(json.dumps(msg))
        
        # End of Stream Marker
        print("[Sender] Sending End-of-Stream marker...")
        await ws.send(json.dumps({"text": ""}))

    async def receiver(self, ws):
        """Receives and plays audio."""
        print("[Receiver] Waiting for audio...")
        
        audio_playback_cursor = 0.0 # Virtual playback cursor in seconds relative to start of first audio
        first_audio_arrival_time = None

        async for message in ws:
            data = json.loads(message)

            if "error" in data:
                print(f"[Error] {data['error']}")
                break

            if "audio" in data and data["audio"]:
                # Decode Base64 -> Raw PCM16
                chunk = base64.b64decode(data["audio"])
                
                now = time.time()
                chunk_duration = len(chunk) / (self.sample_rate * 2) # 16 bit = 2 bytes
                
                # Measure TTFT (Time To First Audio)
                if self.metrics["packages"] == 0:
                    ttft = (now - self.start_time) * 1000
                    self.metrics["ttft"] = ttft
                    print(f"\n--- TTFT (Network + Inference): {ttft:.2f} ms ---")
                    
                    first_audio_arrival_time = now
                    audio_playback_cursor = chunk_duration # First chunk plays immediately
                    print(f"    [Chunk 001] Dur: {chunk_duration*1000:.0f}ms | Buffer health: OK (First Chunk)")
                else:
                    # Calculate real-world time elapsed since first chunk arrived
                    real_time_elapsed = now - first_audio_arrival_time
                    
                    # Gap Analysis:
                    # audio_playback_cursor: How much audio we had before this new chunk arrived
                    # real_time_elapsed: How much time has actually passed
                    # If real_time_elapsed > audio_playback_cursor, it means we ran out of audio buffer and had silence.
                    
                    gap = real_time_elapsed - audio_playback_cursor
                    
                    if gap > 0.005: # Consider > 5ms as a real gap (ignore jitter noise)
                        print(f"    [Chunk {self.metrics['packages']+1:03d}] Dur: {chunk_duration*1000:.0f}ms | ⚠️ STALL DETECTED: {gap*1000:.0f} ms silence")
                    else:
                        buffer_remaining = audio_playback_cursor - real_time_elapsed
                        print(f"    [Chunk {self.metrics['packages']+1:03d}] Dur: {chunk_duration*1000:.0f}ms | Buffer OK (+{buffer_remaining*1000:.0f} ms reserve)")
                    
                    # Update our virtual playback cursor with the new chunk
                    audio_playback_cursor += chunk_duration

                # --- DEBUG: SAVE CHUNK ---
                chunk_filename = os.path.join(self.debug_dir, f"chunk_{self.metrics['packages']:03d}.wav")
                try:
                    with wave.open(chunk_filename, 'wb') as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2) # 16 bit
                        wf.setframerate(self.sample_rate)
                        wf.writeframes(chunk)
                    # print(f"[Debug] Saved {chunk_filename} ({len(chunk)} bytes)")
                except Exception as e:
                    print(f"[Debug] Error saving chunk: {e}")

                self.metrics["packages"] += 1
                self.audio_buffer.extend(chunk)

            # Completion flag
            if data.get("isFinal", False):
                print("[Receiver] Received isFinal: True. Generation complete.")
                break

    async def run(self, text):
        # Generator to split text into chunks
        def text_generator(full_text, chunk_size=20): 
            for i in range(0, len(full_text), chunk_size):
                yield full_text[i:i+chunk_size]

        try:
            async with websockets.connect(self.url) as ws:
                print(f"[Client] Connected to {self.url}")
                
                await asyncio.gather(
                    self.sender(ws, text_generator(text)),
                    self.receiver(ws)
                )
        except Exception as e:
            print(f"Connection Error: {e}")
        finally:
            self.cleanup()

    def cleanup(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.p:
            self.p.terminate()
        
        if self.save_path and len(self.audio_buffer) > 0:
            with wave.open(self.save_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2) # 16 bit
                wf.setframerate(self.sample_rate)
                wf.writeframes(self.audio_buffer)
            print(f"\nFull Audio saved to: {self.save_path}")

        print(f"Total packages: {self.metrics['packages']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CosyVoice Streaming Client (ElevenLabs Protocol)")
    parser.add_argument("--host", default="0.0.0.0", help="Server Host")
    parser.add_argument("--port", default="60216", help="Server Port")
    parser.add_argument("--voice-id", default="001", help="Voice IDS")
    parser.add_argument("--text", default="Я продаю ПВХ панели каждый день тоннами. Не хотите-ли купить?", help="Text to speak")
    parser.add_argument("--sr", type=int, default=16_000, help="Sample rate (e.g. 24000)")
    parser.add_argument("--save", default="cosy_stream_output.wav", help="Output filename")

    args = parser.parse_args()

    client = CosyVoiceStreamingClient(
        host=args.host,
        port=args.port,
        voice_id=args.voice_id,
        sample_rate=args.sr,
        save_path=args.save
    )

    try:
        asyncio.run(client.run(args.text))
    except KeyboardInterrupt:
        print("\nStopped by user")
