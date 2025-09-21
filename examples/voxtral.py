from transformers import VoxtralForConditionalGeneration, AutoProcessor
import torch

repo_id = "mistralai/Voxtral-Mini-3B-2507"
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained(repo_id)
model = VoxtralForConditionalGeneration.from_pretrained(
    repo_id, torch_dtype=torch.bfloat16, device_map=device
)

# Use a transcription request
# This uses processor.apply_transcription_request
inputs = processor.apply_transcription_request(
    language="en", audio="test\\obama.mp3", model_id=repo_id
)
inputs = inputs.to(device, dtype=torch.bfloat16)

outputs = model.generate(**inputs, max_new_tokens=500)
decoded = processor.batch_decode(
    outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
)

print("Transcription:")
print(decoded[0])
