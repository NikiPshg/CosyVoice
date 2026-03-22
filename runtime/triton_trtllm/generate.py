#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import subprocess
import glob
import torch
import jiwer
import re
import string
from transformers import AutoModel
from datetime import datetime

# ================= НАСТРОЙКИ =================
SERVER_SR = "16_000"
CLIENT_SCRIPT = "/root/CosyVoice/runtime/triton_trtllm/websocket_test.py"
TEXTS_FILE = "/root/CosyVoice/runtime/triton_trtllm/texts.txt"
VOICES_DIR = "/root/CosyVoice/runtime/triton_trtllm/voices"
OUTPUT_DIR = "./output"
MAX_TEXTS_PER_VOICE = 20
# =============================================

def normalize_text(text):
    """
    Нормализация текста для CER/WER:
    - lower case
    - удаление пунктуации
    - удаление лишних пробелов
    """
    # 1. Lowercase
    text = text.lower()
    
    # 2. Удаление пунктуации (русская + английская)
    # Можно использовать string.punctuation + русские символы
    punctuation = string.punctuation + "«»„""''""–—…"
    text = text.translate(str.maketrans('', '', punctuation))
    
    # 3. Удаление лишних пробелов
    text = ' '.join(text.split())
    
    return text

def load_texts(path, limit=None):
    with open(path, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    return texts[:limit] if limit else texts

def get_available_voices(voices_dir):
    voices = []
    wav_files = glob.glob(os.path.join(voices_dir, "*.wav"))
    for wav in wav_files:
        base = os.path.splitext(os.path.basename(wav))[0]
        txt = os.path.join(voices_dir, f"{base}.txt")
        if os.path.exists(txt):
            voices.append(base)
    voices.sort()
    print(f"Найдено референсов: {len(voices)}")
    return voices

def generate_audio(voice_id, text, output_wav_path):
    """Генерация аудио через cosy_client.py"""
    safe_text = text.replace('"', '\\"').replace('$', '\\$')
    shell_cmd = f'python3 {CLIENT_SCRIPT} --voice-id {voice_id} --text "{safe_text}" --save "{output_wav_path}"'
    
    try:
        subprocess.run(shell_cmd, shell=True, check=True, timeout=60)
        if os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 1024:
            return True
    except Exception as e:
        print(f"    ! Ошибка генерации: {e}")
    return False

def transcribe_audio(model, audio_path, device):
    try:
        result = model.transcribe(audio_path)
        return result.strip() if result else ""
    except Exception as e:
        print(f"    ! Ошибка транскрибации: {e}")
        return ""

def calculate_metrics(original, transcribed):
    """Считает CER и WER на нормализованном тексте"""
    # Нормализуем оба текста перед сравнением
    original_norm = normalize_text(original)
    transcribed_norm = normalize_text(transcribed)
    
    if not original_norm or not transcribed_norm:
        return 1.0, 1.0
    
    cer = jiwer.cer(original_norm, transcribed_norm)
    wer = jiwer.wer(original_norm, transcribed_norm)
    return cer, wer

def normalize_to_percent(value):
    return value * 100

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Загрузка модели оценки (GigaAM)...")
    device = torch.device("cpu")
    model = AutoModel.from_pretrained(
        "ai-sage/GigaAM-v3",
        revision="e2e_rnnt",
        trust_remote_code=True
    ).to(device)
    model.eval()
    
    texts = load_texts(TEXTS_FILE, limit=MAX_TEXTS_PER_VOICE)
    voices = get_available_voices(VOICES_DIR)
    
    if not voices or not texts:
        print("Нет данных для обработки!")
        return
    
    print(f"План: {len(voices)} голосов × {len(texts)} текстов")
    
    all_voice_stats = []
    
    for voice in voices:

        if 'vitalina' not in voice:
            continue
        
        voice_dir = os.path.join(OUTPUT_DIR, voice)
        os.makedirs(voice_dir, exist_ok=True)
        
        print(f"\n=== Голос: {voice} ===")
        
        voice_cer_sum = 0.0
        voice_wer_sum = 0.0
        voice_count = 0
        samples_data = []
        
        for i, text in enumerate(texts):
            audio_filename = f"{voice}_{i}.wav"
            audio_path = os.path.join(voice_dir, audio_filename)
            
            print(f"  [{i+1}/{len(texts)}] Генерация...", end=" ")
            
            gen_ok = generate_audio(voice, text, audio_path)
            
            if not gen_ok:
                print("FAILED")
                continue
            
            print("OK")
            print(f"    Транскрибация...", end=" ")
            transcribed = transcribe_audio(model, audio_path, device)
            
            cer_raw, wer_raw = calculate_metrics(text, transcribed)
            cer_pct = normalize_to_percent(cer_raw)
            wer_pct = normalize_to_percent(wer_raw)
            
            voice_cer_sum += cer_pct
            voice_wer_sum += wer_pct
            voice_count += 1
            
            # Сохраняем и нормализованную версию для отчета
            samples_data.append({
                'text_id': i,
                'original': text,
                'original_norm': normalize_text(text),
                'transcribed': transcribed,
                'transcribed_norm': normalize_text(transcribed),
                'cer': cer_pct,
                'wer': wer_pct
            })
            
            print(f"CER={cer_pct:.2f}%, WER={wer_pct:.2f}%")
        
        if voice_count > 0:
            avg_cer = voice_cer_sum / voice_count
            avg_wer = voice_wer_sum / voice_count
            
            all_voice_stats.append({
                'voice': voice,
                'avg_cer': avg_cer,
                'avg_wer': avg_wer,
                'samples': voice_count,
                'details': samples_data
            })
            
            # Детальный лог по сэмплам
            with open(os.path.join(voice_dir, "samples_log.txt"), "w", encoding="utf-8") as f:
                for s in samples_data:
                    f.write(f"=== Sample {s['text_id']} ===\n")
                    f.write(f"Original (raw):    {s['original']}\n")
                    f.write(f"Original (norm):   {s['original_norm']}\n")
                    f.write(f"Transcribed (raw): {s['transcribed']}\n")
                    f.write(f"Transcribed (norm):{s['transcribed_norm']}\n")
                    f.write(f"CER: {s['cer']:.2f}%\n")
                    f.write(f"WER: {s['wer']:.2f}%\n\n")
            
            # Индивидуальный resume.txt
            with open(os.path.join(voice_dir, "resume.txt"), "w", encoding="utf-8") as f:
                f.write(f"Voice: {voice}\n")
                f.write(f"Total samples: {voice_count}\n")
                f.write(f"Average CER: {avg_cer:.2f}%\n")
                f.write(f"Average WER: {avg_wer:.2f}%\n")
            
            print(f"  >>> RESUME: CER={avg_cer:.2f}%, WER={avg_wer:.2f}%")
        else:
            print(f"  >>> Нет успешных генераций")
    
    # ==========================================
    # ОБЩИЙ ОТЧЕТ ./output/resume.txt
    # ==========================================
    global_resume_path = os.path.join(OUTPUT_DIR, "resume.txt")
    
    with open(global_resume_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("COSYVOICE EVALUATION REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total voices: {len(all_voice_stats)}\n")
        f.write(f"Samples per voice: {MAX_TEXTS_PER_VOICE}\n")
        f.write(f"Text normalization: lowercase, no punctuation\n")
        f.write("=" * 70 + "\n\n")
        
        # Топ по CER
        f.write("🏆 TOP VOICES BY CER (Character Error Rate)\n")
        f.write("-" * 70 + "\n")
        sorted_by_cer = sorted(all_voice_stats, key=lambda x: x['avg_cer'])
        for rank, stat in enumerate(sorted_by_cer, 1):
            f.write(f"{rank:2}. {stat['voice']:25} | CER: {stat['avg_cer']:6.2f}% | WER: {stat['avg_wer']:6.2f}%\n")
        
        f.write("\n")
        
        # Топ по WER
        f.write("🏆 TOP VOICES BY WER (Word Error Rate)\n")
        f.write("-" * 70 + "\n")
        sorted_by_wer = sorted(all_voice_stats, key=lambda x: x['avg_wer'])
        for rank, stat in enumerate(sorted_by_wer, 1):
            f.write(f"{rank:2}. {stat['voice']:25} | WER: {stat['avg_wer']:6.2f}% | CER: {stat['avg_cer']:6.2f}%\n")
        
        f.write("\n")
        
        # Полная таблица
        f.write("📊 FULL RANKING TABLE\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Rank':<5} | {'Voice':<25} | {'CER':<10} | {'WER':<10} | {'Samples':<8}\n")
        f.write("-" * 70 + "\n")
        for rank, stat in enumerate(sorted_by_cer, 1):
            f.write(f"{rank:<5} | {stat['voice']:<25} | {stat['avg_cer']:>8.2f}% | {stat['avg_wer']:>8.2f}% | {stat['samples']:<8}\n")
        
        f.write("\n")
        f.write("=" * 70 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 70 + "\n")
    
    print("\n" + "=" * 70)
    print("ОБЩИЙ ОТЧЕТ СОХРАНЕН: ./output/resume.txt")
    print("=" * 70)
    
    print("\n🏆 TOP 5 BY CER:")
    for stat in sorted_by_cer[:5]:
        print(f"  {stat['voice']:25} | CER: {stat['avg_cer']:6.2f}%")
    
    print("\n🏆 TOP 5 BY WER:")
    for stat in sorted_by_wer[:5]:
        print(f"  {stat['voice']:25} | WER: {stat['avg_wer']:6.2f}%")

if __name__ == "__main__":
    try:
        import jiwer
    except ImportError:
        print("Установите: pip install jiwer")
        sys.exit(1)
    
    main()