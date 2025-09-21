from openai import OpenAI

LLM_MODEL_ID = "mistralai/magistral-small-2509"

# OpenAI settings
OPENAI_API_KEY = "my_super_secret_key"  # set to your key to use OpenAI models
OPENAI_API_BASE_URL = "http://localhost:1234/v1"

llm = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_BASE_URL,
)

chat_history = [
    {
        "role": "system",
        "content": "You are a helpful assistant",
    },
    {
        "role": "user",
        "content": "Hello, why is the sky blue?",
    },
]

output = llm.chat.completions.create(
    model=LLM_MODEL_ID,
    messages=chat_history,
    stream=True,
)


def sentence_iterator(stream):
    buffer = ""
    for chunk in stream:
        for choice in chunk.choices:
            content = choice.delta.content
            if content is not None:
                buffer += content
                while "." in buffer:
                    sentence, buffer = buffer.split(".", 1)
                    yield sentence.strip() + "."

    if buffer:
        yield buffer.strip()


for sentence in sentence_iterator(output):
    print("Received sentence:", sentence)
