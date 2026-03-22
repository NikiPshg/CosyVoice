import re
import logging
import numpy as np
import torchaudio
import pyrubberband as pyrb
from ruaccent import RUAccent
import os

TARGET_SR = int(os.getenv('TARGET_SR', '16000'))
TRITON_OUTPUT_SR = int(os.getenv('TRITON_OUTPUT_SR', '24000'))

MAX_SENTENCE_LEN = int(os.getenv('MAX_SENTENCE_LEN', '300')) 
MIN_CLAUSE_LEN = int(os.getenv('MIN_CLAUSE_LEN', '35'))
MIN_CHUNK_LEN = int(os.getenv('MIN_CHUNK_LEN', '150')) 

VOICES_DIR = os.getenv('VOICES_DIR', './voices') 

_SENTENCE_RE = re.compile(r'([^.!?]+[.!?]+)') 
_CLAUSE_RE = re.compile(r'[,:;]\s+|\s+—\s+')

LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO').upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format='%(asctime)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

RUACCENT_DEVICE = os.getenv('RUACCENT_DEVICE', 'CPU').upper()
accentizer = RUAccent()
accentizer.load(omograph_model_size='turbo3.1', use_dictionary=True, tiny_mode=False, device=RUACCENT_DEVICE, workdir=None)

resampler = None
if TRITON_OUTPUT_SR != TARGET_SR:
    resampler = torchaudio.transforms.Resample(TRITON_OUTPUT_SR, TARGET_SR)

voice_cache = {}

def load_voices():
    if not os.path.exists(VOICES_DIR):
        logger.warning(f"Voices folder not found: {VOICES_DIR}. Create it and add .wav and .txt files.")
        return

    loaded_count = 0
    for filename in os.listdir(VOICES_DIR):
        if filename.endswith(".wav"):
            voice_id = filename[:-4]
            wav_path = os.path.join(VOICES_DIR, filename)
            txt_path = os.path.join(VOICES_DIR, f"{voice_id}.txt")

            if not os.path.exists(txt_path):
                logger.warning(f"Skipped voice {voice_id}: no text file {txt_path}")
                continue

            with open(txt_path, "r", encoding="utf-8") as f:
                ref_text = f.read().strip()

            wav, sr = torchaudio.load(wav_path)
            
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
                
            if sr != 16000:
                wav = torchaudio.transforms.Resample(sr, 16000)(wav)
            
            wav_np = wav.squeeze().numpy().astype(np.float32)

            voice_cache[voice_id] = {
                "wav": wav_np,
                "text": ref_text
            }
            loaded_count += 1
            
    logger.info(f"Successfully loaded {loaded_count} voices to cache.")

def _split_long_sentence(sentence):
    positions = [m.end() for m in _CLAUSE_RE.finditer(sentence)]
    if not positions:
        return [sentence]
    chunks = []
    start = 0
    for pos in positions:
        if (pos - start) >= MIN_CLAUSE_LEN:
            chunks.append(sentence[start:pos].strip())
            start = pos
    tail = sentence[start:].strip()
    if tail:
        chunks.append(tail)
    return chunks if chunks else [sentence]

def split_into_sentences(text, is_first_chunk=False, is_flush=False):
    """
    Smart text splitting:
    - is_first_chunk=True: send the first sentence as soon as possible.
    - is_first_chunk=False: collect sentences until MIN_CHUNK_LEN for smooth intonation.
    - is_flush=True: send the entire buffer (split only if OOM limit is exceeded).
    """
    if not text.strip():
        return [], text

    if is_flush:
        chunks = []
        current_chunk = ""
        sentences = _SENTENCE_RE.findall(text)
        if not sentences:
            return [text.strip()], ""
            
        for s in sentences:
            if len(current_chunk) + len(s) > MAX_SENTENCE_LEN:
                if current_chunk: chunks.append(current_chunk.strip())
                current_chunk = s
            else:
                current_chunk += s
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        last_pos = sum(len(s) for s in sentences)
        remainder = text[last_pos:].strip()
        if remainder:
            if chunks and len(chunks[-1]) + len(remainder) <= MAX_SENTENCE_LEN:
                chunks[-1] += " " + remainder
            else:
                chunks.append(remainder)
                
        return chunks, ""

    sentences = _SENTENCE_RE.findall(text)
    last_pos = 0
    for m in _SENTENCE_RE.finditer(text):
        last_pos = m.end()
        
    complete_text = text[:last_pos]
    remainder = text[last_pos:]

    if not complete_text:
        return [], remainder

    if is_first_chunk:
        first_sentence = sentences[0]
        if len(first_sentence) > MAX_SENTENCE_LEN:
            parts = _split_long_sentence(first_sentence)
            yield_text = parts[0]
            new_remainder = complete_text[len(yield_text):] + remainder
            return [yield_text], new_remainder
        else:
            new_remainder = complete_text[len(first_sentence):] + remainder
            return [first_sentence], new_remainder

    if len(complete_text) < MIN_CHUNK_LEN:
        return [], text

    chunks = []
    current_chunk = ""
    for s in sentences:
        if len(current_chunk) + len(s) > MAX_SENTENCE_LEN:
            if current_chunk: chunks.append(current_chunk.strip())
            current_chunk = s
        else:
            current_chunk += (" " + s) if current_chunk else s

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks, remainder

def apply_time_stretch(audio_data, sample_rate, speed):
    if speed == 1.0:
        return audio_data
    return pyrb.time_stretch(audio_data, sample_rate, speed)

def resample_audio(audio_tensor):
    if resampler:
        return resampler(audio_tensor.unsqueeze(0)).squeeze(0)
    return audio_tensor

def prepare_triton_inputs(protocol_client, target_text, gen_params, voice_id="anastasia"):
    inputs = []
    
    # 1. Target Text
    txt_in = protocol_client.InferInput("target_text", [1, 1], "BYTES")
    txt_in.set_data_from_numpy(np.array([[target_text]], dtype=object))
    inputs.append(txt_in)
    
    # 2. Reference Audio & Text
    if voice_id not in voice_cache:
        if voice_cache:
            fallback_voice = list(voice_cache.keys())[0]
            logger.warning(f"Voice '{voice_id}' not found. Using '{fallback_voice}'")
            voice_id = fallback_voice
        else:
            raise RuntimeError("No voices in cache! Add files to voices folder.")

    voice_data = voice_cache[voice_id]
    wav_np = voice_data["wav"]
    ref_text = voice_data["text"]

    wav_in = protocol_client.InferInput("reference_wav", [1, len(wav_np)], "FP32")
    wav_in.set_data_from_numpy(np.array([wav_np], dtype=np.float32))
    inputs.append(wav_in)

    len_in = protocol_client.InferInput("reference_wav_len", [1, 1], "INT32")
    len_in.set_data_from_numpy(np.array([[len(wav_np)]], dtype=np.int32))
    inputs.append(len_in)

    ref_txt_in = protocol_client.InferInput("reference_text", [1, 1], "BYTES")
    ref_txt_in.set_data_from_numpy(np.array([[ref_text]], dtype=object))
    inputs.append(ref_txt_in)

    params_mapping = {
        'temperature': ('temperature', 'FP32'),
        'top_p': ('top_p', 'FP32'),
        'top_k': ('top_k', 'INT32'),
        'repetition_penalty': ('repetition_penalty', 'FP32')
    }
    
    for param_key, (triton_name, dtype) in params_mapping.items():
        value = gen_params.get(param_key)
        if value is not None:
            param_input = protocol_client.InferInput(triton_name, [1, 1], dtype)
            if dtype == 'INT32':
                param_data = np.array([[int(value)]], dtype=np.int32)
            else:
                param_data = np.array([[float(value)]], dtype=np.float32)
            param_input.set_data_from_numpy(param_data)
            inputs.append(param_input)
            
    outputs = [protocol_client.InferRequestedOutput("waveform")]
    return inputs, outputs