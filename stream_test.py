"""
Ollama REST API ストリーミング体験スクリプト。
非ストリーミング（stream=False）とストリーミング（stream=True）の差を体感する。
"""
import json
import time

from ollama_local import generate_response

MODEL = "llama3.1:8b"
PROMPT = "Pythonで階乗を計算する関数を再帰なしで書いて。例外処理も入れて。"


def test_non_streaming():
    """非ストリーミング：全部生成完了してから一括で返る"""
    print("=" * 60)
    print("[非ストリーミング] stream=False")
    print("=" * 60)
    start = time.time()

    with generate_response(
        {
            "model": MODEL,
            "prompt": PROMPT,
            "stream": False,
        },
    ) as response:
        data = response.json()

    elapsed = time.time() - start
    print(data["response"])
    print()
    print(f"--- 結果 ---")
    print(f"全体所要時間: {elapsed:.2f}秒")
    print(f"生成tokens: {data['eval_count']}")
    print(f"eval_duration: {data['eval_duration'] / 1e9:.2f}秒")
    print(f"tok/sec: {data['eval_count'] / (data['eval_duration'] / 1e9):.2f}")
    print(f"※ 最初の1文字が表示されるまで全体所要時間ぶん待たされる")


def test_streaming():
    """ストリーミング：トークンが生成されるたびに順次返る"""
    print()
    print("=" * 60)
    print("[ストリーミング] stream=True")
    print("=" * 60)
    start = time.time()
    first_token_time = None
    token_count = 0

    with generate_response(
        {
            "model": MODEL,
            "prompt": PROMPT,
            "stream": True,
        },
        stream=True,
    ) as response:
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if first_token_time is None and chunk.get("response"):
                first_token_time = time.time() - start
            # トークンを即座に表示
            print(chunk.get("response", ""), end="", flush=True)
            token_count += 1
            if chunk.get("done"):
                elapsed = time.time() - start
                print()
                print()
                print(f"--- 結果 ---")
                print(f"全体所要時間: {elapsed:.2f}秒")
                print(f"最初のトークンまで: {first_token_time:.2f}秒 (TTFT)")
                print(f"生成tokens (チャンク数): {token_count}")
                print(f"eval_count (公式): {chunk['eval_count']}")
                print(f"tok/sec: {chunk['eval_count'] / (chunk['eval_duration'] / 1e9):.2f}")
                print(f"※ 1秒以内に最初のトークンが見え始める、体感的に速い")
                break


if __name__ == "__main__":
    test_non_streaming()
    test_streaming()
