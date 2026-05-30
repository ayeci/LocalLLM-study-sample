"""
DeepSeek-R1 Distill 7B でテスト。
reasoning モデル系で、<think>...</think> タグが出力される特徴がある。
"""
import ollama

MODEL = "deepseek-r1:7b"


def test_1_generate():
    """旧式の completion スタイル。プロンプト1本投げて応答1つ受ける。"""
    print("=" * 60)
    print("[1] ollama.generate - シンプルな単発生成")
    print("=" * 60)
    response = ollama.generate(
        model=MODEL,
        prompt="日本語で自己紹介を100文字で書いて",
    )
    print(response["response"])
    print()
    print(f"eval_count: {response['eval_count']}")
    print(f"tok/sec: {response['eval_count'] / (response['eval_duration'] / 1e9):.2f}")


def test_2_chat_with_system():
    """messages 配列スタイル。system プロンプトで挙動を制御。"""
    print()
    print("=" * 60)
    print("[2] ollama.chat - system プロンプトで関西弁化")
    print("=" * 60)
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": "あなたは関西弁を話すフレンドリーなアシスタントです。標準語では絶対に答えません。"},
            {"role": "user", "content": "今日は何曜日？週末の予定はある？"},
        ],
    )
    print(response["message"]["content"])


def test_3_chat_streaming():
    """messages + streaming。chat 履歴を持ちつつトークン即時表示。"""
    print()
    print("=" * 60)
    print("[3] ollama.chat - ストリーミング（forループだけで簡潔）")
    print("=" * 60)
    stream = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "プログラマーの朝のルーティンを5つ箇条書きで"}],
        stream=True,
    )
    for chunk in stream:
        print(chunk["message"]["content"], end="", flush=True)
    print()


def test_4_multi_turn():
    """マルチターン対話。messages 配列に履歴を積んでいく。商用APIと完全同じパターン。"""
    print()
    print("=" * 60)
    print("[4] マルチターン対話 - 履歴を持って文脈を維持")
    print("=" * 60)

    messages = []

    # Turn 1
    messages.append({"role": "user", "content": "私の名前は太郎です。趣味は将棋です。"})
    response = ollama.chat(model=MODEL, messages=messages)
    print(f"USER: {messages[-1]['content']}")
    print(f"AI:   {response['message']['content']}")
    messages.append(response["message"])  # 履歴に積む

    # Turn 2 - 文脈テスト
    messages.append({"role": "user", "content": "私の名前と趣味を覚えていますか？"})
    response = ollama.chat(model=MODEL, messages=messages)
    print()
    print(f"USER: {messages[-1]['content']}")
    print(f"AI:   {response['message']['content']}")


def test_5_reasoning():
    """DeepSeek-R1 の真骨頂：論理推論。<think>タグが出るか確認。"""
    print()
    print("=" * 60)
    print("[5] 推論力テスト - 数列パターン（DeepSeek-R1の本領）")
    print("=" * 60)
    response = ollama.generate(
        model=MODEL,
        prompt="次の数列のパターンを見つけて、? に入る数を答えて：2, 6, 12, 20, 30, ?",
    )
    print(response["response"])
    print()
    print(f"eval_count: {response['eval_count']}")
    print(f"tok/sec: {response['eval_count'] / (response['eval_duration'] / 1e9):.2f}")


if __name__ == "__main__":
    test_1_generate()
    test_2_chat_with_system()
    test_3_chat_streaming()
    test_4_multi_turn()
    test_5_reasoning()
