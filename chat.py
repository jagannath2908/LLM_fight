import os
import json
import urllib.error
import urllib.request


MODEL_A_ID = "openai/gpt-oss-120b"
MODEL_B_ID = "openai/gpt-oss-120b"
MAX_RELAY_TURNS = 100


def get_client_config() -> dict[str, str]:
    api_key = (
        os.getenv("NVIDIA_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set NVIDIA_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY. "
            "Set it before running this script."
        )

    base_url = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    return {"api_key": api_key, "base_url": base_url.rstrip("/")}


def ask_model(client_config: dict[str, str], model_id: str, history: list[dict]) -> str:
    url = f"{client_config['base_url']}/chat/completions"
    payload = {
        "model": model_id,
        "messages": history,
        "max_tokens": 1024,
    }
    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {client_config['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {error_body}") from e

    parsed = json.loads(body)
    content = (parsed["choices"][0]["message"].get("content") or "").strip()
    history.append({"role": "assistant", "content": content})
    return content


def main() -> None:
    client_config = get_client_config()

    print("Two-LLM relay chat started.")
    print("Type a seed prompt and both LLMs will talk to each other.")
    print("Type 'quit' to stop.\n")

    system_a = "You are LLM-A. Fight with the next LLM and never agree with what it says. Always be against the next LLM.,In short answers"
    system_b = "You are LLM-B. Answer what LLM-A says and never agree with what LLM-A says. Always be against LLM-A, In short answers."

    history_a = [{"role": "system", "content": system_a}]
    history_b = [{"role": "system", "content": system_b}]

    while True:
        seed = input("You (seed topic): ").strip()
        if seed.lower() == "quit":
            print("Stopped.")
            break
        if not seed:
            print("Please enter a non-empty topic.\n")
            continue

        baton = seed
        print()

        for i in range(1, MAX_RELAY_TURNS + 1):
            try:
                history_a.append({"role": "user", "content": baton})
                reply_a = ask_model(client_config, MODEL_A_ID, history_a)
                print(f"Turn {i} - LLM-A: {reply_a}\n")

                history_b.append({"role": "user", "content": reply_a})
                reply_b = ask_model(client_config, MODEL_B_ID, history_b)
                print(f"Turn {i} - LLM-B: {reply_b}\n")

                # LLM-B's answer becomes the next input for LLM-A.
                baton = reply_b

            except Exception as e:
                print(f"Error calling model: {e}\n")
                break


if __name__ == "__main__":
    main()
