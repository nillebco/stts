#!/usr/bin/env python3
"""Voice CLI - Text-to-speech and speech-to-text using MLX Audio models."""

import argparse
import subprocess
import sys
import wave

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load as load_tts

MODEL_SHORTCUTS = {
    "kokoro-tts": "mlx-community/Kokoro-82M-bf16",
    "kokoro": "mlx-community/Kokoro-82M-bf16",
    "voxtral-tts": "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit",
    "voxtral": "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit",
}

DEFAULT_MODEL = "kokoro-tts"

STT_MODEL_ID = "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"

DEFAULT_VOICES = {
    "mlx-community/Kokoro-82M-bf16": "af_heart",
    "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit": "neutral_female",
}

VOICES = {
    "kokoro": {
        "American English (F)": ["af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky"],
        "American English (M)": ["am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa"],
        "British English (F)": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily"],
        "British English (M)": ["bm_daniel", "bm_fable", "bm_george", "bm_lewis"],
        "Spanish": ["ef_dora", "em_alex", "em_santa"],
        "French": ["ff_siwis"],
        "Hindi": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
        "Italian": ["if_sara", "im_nicola"],
        "Japanese": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"],
        "Portuguese": ["pf_dora", "pm_alex", "pm_santa"],
        "Chinese": ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"],
    },
    "voxtral": {
        "English": ["casual_male", "casual_female", "cheerful_female", "neutral_male", "neutral_female"],
        "French": ["fr_male", "fr_female"],
        "Spanish": ["es_male", "es_female"],
        "German": ["de_male", "de_female"],
        "Italian": ["it_male", "it_female"],
        "Portuguese": ["pt_male", "pt_female"],
        "Dutch": ["nl_male", "nl_female"],
        "Arabic": ["ar_male"],
        "Hindi": ["hi_male", "hi_female"],
    },
}


def resolve_model(name):
    return MODEL_SHORTCUTS.get(name, name)


def model_family(model_id):
    model_id = resolve_model(model_id)
    if "Kokoro" in model_id:
        return "kokoro"
    return "voxtral"


def default_voice(model_id):
    return DEFAULT_VOICES.get(resolve_model(model_id), "af_heart")


def cmd_voices(args):
    family = model_family(args.model) if hasattr(args, "model") else None
    families = {family: VOICES[family]} if family and family in VOICES else VOICES
    for fam, langs in families.items():
        print(f"\n=== {fam} ===")
        total = 0
        for language, voices in langs.items():
            print(f"\n  {language}")
            print(f"    {', '.join(voices)}")
            total += len(voices)
        print(f"\n  Total: {total} preset voices")


def cmd_models(args):
    print("Available model shortcuts:")
    seen = {}
    for shortcut, model_id in MODEL_SHORTCUTS.items():
        seen.setdefault(model_id, []).append(shortcut)
    for model_id, shortcuts in seen.items():
        default = " (default)" if any(s == DEFAULT_MODEL for s in shortcuts) else ""
        print(f"  {', '.join(shortcuts)} -> {model_id}{default}")
    print(f"\nYou can also pass a full model ID directly with --model.")


def save_audio(result, output_path):
    audio = np.array(result.audio, dtype=np.float32)
    audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(output_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(result.sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return output_path


def play_audio(path):
    subprocess.run(["afplay", path], check=True)


def cmd_say(args):
    model_id = resolve_model(args.model)
    voice = args.voice or default_voice(args.model)
    model = load_tts(model_id)
    for result in model.generate(text=args.text, voice=voice):
        pass
    out = save_audio(result, args.output)
    print(f"Saved {result.audio_duration} to {out}")
    if not args.no_play:
        play_audio(out)


def cmd_clone(args):
    model_id = resolve_model(args.model)
    model = load_tts(model_id)
    for result in model.generate(text=args.text, ref_audio=args.ref_audio):
        pass
    out = save_audio(result, args.output)
    print(f"Saved {result.audio_duration} to {out}")
    if not args.no_play:
        play_audio(out)


def cmd_transcribe(args):
    from mlx_audio.stt.utils import load as load_stt

    model = load_stt(STT_MODEL_ID)
    if args.stream:
        for chunk in model.generate(args.audio, transcription_delay_ms=args.delay):
            print(chunk, end="", flush=True)
        print()
    else:
        result = model.generate(args.audio, transcription_delay_ms=args.delay)
        print(result.text)


def cmd_serve(args):
    import io
    import os
    import tempfile
    import uuid

    import uvicorn
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from mlx_audio.stt.utils import load as load_stt

    api = FastAPI()
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    stt_model = load_stt(STT_MODEL_ID)

    MIME_TO_EXT = {
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/webm": ".webm",
        "audio/mpeg": ".mp3",
        "audio/mp4": ".mp4",
        "audio/ogg": ".ogg",
        "audio/flac": ".flac",
        "audio/aac": ".aac",
    }

    def _prepare_wav_input(file: UploadFile, content: bytes) -> str:
        content_type = file.content_type or ""
        ext = MIME_TO_EXT.get(content_type, os.path.splitext(file.filename or "")[1] or ".wav")
        tmp_input = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}{ext}")
        with open(tmp_input, "wb") as f:
            f.write(content)

        if ext == ".wav":
            return tmp_input

        tmp_wav = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.wav")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_input, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", tmp_wav],
            capture_output=True,
        )
        os.unlink(tmp_input)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed: {result.stderr.decode()}")
        return tmp_wav

    @api.post("/v1/audio/transcriptions")
    async def transcribe_audio(
        file: UploadFile = File(...),
        model: str = Form("base"),
        language: str = Form("en"),
    ):
        wav_path = None
        try:
            content = await file.read()
            wav_path = _prepare_wav_input(file, content)
            result = stt_model.generate(wav_path)
            return JSONResponse(content={"text": result.text})
        except RuntimeError as e:
            return JSONResponse(status_code=500, content={"error": str(e)})
        except Exception as e:
            return JSONResponse(status_code=500, content={"error": f"An unexpected error occurred: {str(e)}"})
        finally:
            if wav_path and os.path.exists(wav_path):
                os.unlink(wav_path)

    port = args.port
    print(f"Starting server on http://0.0.0.0:{port}")
    uvicorn.run(api, host="0.0.0.0", port=port)


def main():
    parser = argparse.ArgumentParser(description="Voice CLI - TTS and STT using MLX Audio")
    sub = parser.add_subparsers(dest="command", required=True)

    voices_parser = sub.add_parser("voices", help="List available voices")
    voices_parser.add_argument("-m", "--model", default=None, help="Filter voices for a specific model")
    sub.add_parser("models", help="List available model shortcuts")

    say_parser = sub.add_parser("say", help="Pronounce the given text")
    say_parser.add_argument("text", help="Text to pronounce")
    say_parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"TTS model shortcut or full ID (default: {DEFAULT_MODEL})")
    say_parser.add_argument("-v", "--voice", default=None, help="Voice to use (default: model-dependent)")
    say_parser.add_argument("-o", "--output", default="output.wav", help="Output WAV file (default: output.wav)")
    say_parser.add_argument("--no-play", action="store_true", help="Don't play audio after generation")

    clone_parser = sub.add_parser("clone", help="Clone a voice from a reference audio file (3-30s, 24kHz mono recommended)")
    clone_parser.add_argument("text", help="Text to pronounce with the cloned voice")
    clone_parser.add_argument("ref_audio", help="Path to reference audio file (WAV, 3-30s, 24kHz mono recommended)")
    clone_parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"TTS model shortcut or full ID (default: {DEFAULT_MODEL})")
    clone_parser.add_argument("-o", "--output", default="output.wav", help="Output WAV file (default: output.wav)")
    clone_parser.add_argument("--no-play", action="store_true", help="Don't play audio after generation")

    transcribe_parser = sub.add_parser("transcribe", help="Transcribe audio to text using Voxtral Mini STT")
    transcribe_parser.add_argument("audio", help="Path to audio file to transcribe")
    transcribe_parser.add_argument("-s", "--stream", action="store_true", help="Stream transcription output")
    transcribe_parser.add_argument("-d", "--delay", type=int, default=480, help="Transcription delay in ms (240-2400, default: 480)")

    serve_parser = sub.add_parser("serve", help="Start OpenAI-compatible transcription API server")
    serve_parser.add_argument("-p", "--port", type=int, default=4444, help="Port to listen on (default: 4444)")

    args = parser.parse_args()

    if args.command == "voices":
        cmd_voices(args)
    elif args.command == "models":
        cmd_models(args)
    elif args.command == "say":
        cmd_say(args)
    elif args.command == "clone":
        cmd_clone(args)
    elif args.command == "transcribe":
        cmd_transcribe(args)
    elif args.command == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()
