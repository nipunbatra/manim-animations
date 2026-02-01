#!/usr/bin/env python3
"""
Audio generation script for Linear Regression animation.
Can run independently from the video.

Supports:
1. Gemini TTS (best quality, needs GEMINI_API_KEY)
2. gTTS (free fallback)

Usage:
    python generate_audio.py              # Uses Gemini TTS
    python generate_audio.py --gtts       # Uses gTTS (free fallback)
    python generate_audio.py --merge      # Also merge with video
"""

import argparse
import os
import subprocess
from pathlib import Path

# Audio script with timestamps (in seconds) - extended for better pacing
AUDIO_SCRIPT = [
    (0.0, "Linear Regression is a fundamental technique in machine learning."),
    (4.5, "We start with data points, each having an x and y value."),
    (10.0, "Our goal is to find the best fitting line through these points."),
    (16.0, "A line is defined by two parameters: slope and intercept."),
    (22.0, "We write this as y equals theta zero plus theta one times x."),
    (28.0, "But how do we know which line is best?"),
    (33.0, "We define a loss function that measures the error."),
    (39.0, "The loss is the sum of squared differences between actual and predicted values."),
    (48.0, "Let's try different parameter values and see the loss."),
    (54.0, "With these parameters, the loss is quite high."),
    (62.0, "Trying another set of parameters. Still not optimal."),
    (70.0, "And one more attempt. Getting closer."),
    (78.0, "The optimal parameters minimize the loss function."),
    (85.0, "Here's our best fit line with the minimum loss."),
    (93.0, "The red dashed lines show the residuals, the errors we're minimizing."),
    (102.0, "Linear regression finds the parameters that minimize this total squared error."),
    (110.0, "This is the foundation of many machine learning algorithms."),
]

OUTPUT_DIR = Path("media/audio")

# Gemini TTS voices: Aoede, Charon, Fenrir, Kore, Puck
# Charon - male, deep voice
DEFAULT_GEMINI_VOICE = "Charon"


def synthesize_gemini(text: str, output_path: Path, voice: str = DEFAULT_GEMINI_VOICE) -> Path:
    """Synthesize speech using Gemini TTS API."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY environment variable")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice,
                    )
                )
            ),
        ),
    )

    if not response.candidates or not response.candidates[0].content:
        raise ValueError("Empty response from TTS API")

    audio_data = response.candidates[0].content.parts[0].inline_data.data

    # Write raw audio data to temp file
    raw_path = output_path.with_suffix(".raw")
    raw_path.write_bytes(audio_data)

    # Gemini returns raw PCM 24kHz 16-bit mono - convert to mp3
    cmd = [
        "ffmpeg", "-y",
        "-f", "s16le",
        "-ar", "24000",
        "-ac", "1",
        "-i", str(raw_path),
        "-acodec", "libmp3lame",
        "-q:a", "2",
        str(output_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    raw_path.unlink(missing_ok=True)

    return output_path


def generate_with_gemini(output_file: Path, voice: str = DEFAULT_GEMINI_VOICE):
    """Generate audio using Gemini TTS."""
    from pydub import AudioSegment

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clips = []
    for i, (timestamp, text) in enumerate(AUDIO_SCRIPT):
        print(f"Generating clip {i+1}/{len(AUDIO_SCRIPT)}: {text[:50]}...")

        temp_file = OUTPUT_DIR / f"temp_{i}.mp3"
        synthesize_gemini(text, temp_file, voice)

        clip = AudioSegment.from_mp3(temp_file)
        clips.append((timestamp, clip))
        temp_file.unlink()

    # Calculate total duration
    total_duration_ms = int((AUDIO_SCRIPT[-1][0] + 10) * 1000)

    # Create silent audio and overlay clips
    final_audio = AudioSegment.silent(duration=total_duration_ms)
    for timestamp, clip in clips:
        position_ms = int(timestamp * 1000)
        final_audio = final_audio.overlay(clip, position=position_ms)

    final_audio.export(str(output_file), format="mp3")
    print(f"Audio saved to: {output_file}")

    return output_file


def generate_with_gtts(output_file: Path):
    """Generate audio using gTTS (free fallback)."""
    from gtts import gTTS
    from pydub import AudioSegment

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clips = []
    for i, (timestamp, text) in enumerate(AUDIO_SCRIPT):
        print(f"Generating clip {i+1}/{len(AUDIO_SCRIPT)}: {text[:50]}...")

        temp_file = OUTPUT_DIR / f"temp_{i}.mp3"
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(str(temp_file))

        clip = AudioSegment.from_mp3(temp_file)
        clips.append((timestamp, clip))
        temp_file.unlink()

    total_duration_ms = int((AUDIO_SCRIPT[-1][0] + 10) * 1000)
    final_audio = AudioSegment.silent(duration=total_duration_ms)

    for timestamp, clip in clips:
        position_ms = int(timestamp * 1000)
        final_audio = final_audio.overlay(clip, position=position_ms)

    final_audio.export(str(output_file), format="mp3")
    print(f"Audio saved to: {output_file}")

    return output_file


def merge_audio_video(audio_file: Path, video_file: Path, output_file: Path):
    """Merge audio with video using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_file),
        "-i", str(audio_file),
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        str(output_file)
    ]

    print(f"Merging audio and video...")
    subprocess.run(cmd, check=True)
    print(f"Output saved to: {output_file}")


def save_script_file():
    """Save the audio script to a text file."""
    script_file = OUTPUT_DIR / "audio_script.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(script_file, "w") as f:
        f.write("# Linear Regression Audio Script\n")
        f.write("# Format: timestamp (seconds) | text\n\n")
        for timestamp, text in AUDIO_SCRIPT:
            f.write(f"{timestamp:.1f} | {text}\n")

    print(f"Script saved to: {script_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate audio for Linear Regression animation")
    parser.add_argument("--gtts", action="store_true", help="Use gTTS instead of Gemini")
    parser.add_argument("--merge", action="store_true", help="Merge audio with video")
    parser.add_argument("--voice", default=DEFAULT_GEMINI_VOICE,
                        help=f"Gemini voice (Aoede, Charon, Fenrir, Kore, Puck). Default: {DEFAULT_GEMINI_VOICE}")
    parser.add_argument("--video", default="media/videos/linear_regression/720p30/LinearRegression.mp4",
                        help="Video file path for merging")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_file = OUTPUT_DIR / "linear_regression.mp3"

    # Save script
    save_script_file()

    # Generate audio
    if args.gtts:
        generate_with_gtts(audio_file)
    else:
        generate_with_gemini(audio_file, args.voice)

    # Optionally merge with video
    if args.merge:
        video_file = Path(args.video)
        if not video_file.exists():
            print(f"Video file not found: {video_file}")
            print("Run: manim -qm linear_regression.py LinearRegression")
            return

        output_video = video_file.parent / "LinearRegression_with_audio.mp4"
        merge_audio_video(audio_file, video_file, output_video)


if __name__ == "__main__":
    main()
