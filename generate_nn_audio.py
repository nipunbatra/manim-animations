#!/usr/bin/env python3
"""
Audio generation script for Neural Networks animation.
"""

import argparse
import os
import subprocess
from pathlib import Path

# Audio script with timestamps (in seconds)
AUDIO_SCRIPT = [
    (0.0, "Neural Networks are the foundation of modern deep learning."),
    (5.0, "Let's start with a single neuron, the basic building block."),
    (10.0, "A neuron takes multiple inputs, each multiplied by a weight."),
    (16.0, "These weighted inputs are summed together with a bias term."),
    (22.0, "The sum passes through an activation function to produce the output."),
    (28.0, "Common activation functions include sigmoid, tanh, and ReLU."),
    (34.0, "Now let's build a neural network by connecting multiple neurons."),
    (40.0, "The input layer receives the raw data."),
    (45.0, "Hidden layers learn intermediate representations."),
    (50.0, "The output layer produces the final prediction."),
    (55.0, "During forward propagation, data flows from input to output."),
    (62.0, "The network computes a prediction for each input."),
    (68.0, "We measure the error using a loss function."),
    (74.0, "Backpropagation computes gradients of the loss with respect to each weight."),
    (82.0, "Gradient descent updates the weights to minimize the loss."),
    (90.0, "This process repeats until the network learns the desired mapping."),
    (98.0, "Neural networks can approximate any continuous function."),
]

OUTPUT_DIR = Path("media/audio")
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

    raw_path = output_path.with_suffix(".raw")
    raw_path.write_bytes(audio_data)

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


def generate_audio(output_file: Path, voice: str = DEFAULT_GEMINI_VOICE):
    """Generate audio using Gemini TTS."""
    from pydub import AudioSegment

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    clips = []
    for i, (timestamp, text) in enumerate(AUDIO_SCRIPT):
        print(f"Generating clip {i+1}/{len(AUDIO_SCRIPT)}: {text[:50]}...")

        temp_file = OUTPUT_DIR / f"nn_temp_{i}.mp3"
        synthesize_gemini(text, temp_file, voice)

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


def main():
    parser = argparse.ArgumentParser(description="Generate audio for Neural Networks animation")
    parser.add_argument("--merge", action="store_true", help="Merge audio with video")
    parser.add_argument("--voice", default=DEFAULT_GEMINI_VOICE, help="Gemini voice")
    parser.add_argument("--video", default="media/videos/neural_networks/1080p60/NeuralNetworks.mp4",
                        help="Video file path for merging")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_file = OUTPUT_DIR / "neural_networks.mp3"

    generate_audio(audio_file, args.voice)

    if args.merge:
        video_file = Path(args.video)
        if not video_file.exists():
            print(f"Video file not found: {video_file}")
            return

        output_video = video_file.parent / "NeuralNetworks_with_audio.mp4"
        merge_audio_video(audio_file, video_file, output_video)


if __name__ == "__main__":
    main()
