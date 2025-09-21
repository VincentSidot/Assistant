from piper import PiperVoice
import sys
import sounddevice as sd


def fetch_onnx_model(path: str):
    import os

    # Extract the path of the onnx model from the given folder path
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".onnx"):
                return os.path.join(root, file)


# Check if the model name is provided as a command-line argument
if len(sys.argv) > 1:
    ONNX_MODEL_PATH = fetch_onnx_model(f"data/{sys.argv[1]}")
else:
    ONNX_MODEL_PATH = fetch_onnx_model("data/mls")

voice = PiperVoice.load(ONNX_MODEL_PATH)
sample_rate = 22050  # Piper model's sample rate


def synthesize_and_play(text: str):
    with sd.RawOutputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
        blocksize=0,
    ) as stream:
        for rawChunk in voice.synthesize(text):  # yields int16 PCM bytes
            chunk = rawChunk.audio_int16_array
            stream.write(chunk)


if __name__ == "__main__":
    test_text = """Exactement, c’est tout à fait ça. En fait, tous les problèmes
ne se prêtent pas facilement à la formalisation ou à la preuve formelle. Il y a
des systèmes tellement complexes ou tellement riches qu’il devient très difficile,
voire impossible, de les exprimer de manière formelle sans perdre en clarté ou en
praticité. C’est un peu la limite de l’exercice : plus un système est complexe,
plus c’est difficile de tout formaliser de façon rigoureuse."""
    print("Synthesizing and playing test text...")
    synthesize_and_play(test_text)
    print("Done.")
