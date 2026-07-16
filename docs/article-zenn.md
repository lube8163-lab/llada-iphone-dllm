---
title: "Gemma 4 iPhone実験の番外編：dLLMをGGUFで動かしてみる"
emoji: "🌀"
type: "tech"
topics: ["ios", "llm", "gguf", "llama", "swift"]
published: false
---

## はじめに

前回まで、Gemma 4 12B を Core ML 化して iPhone 実機で動かす実験をしていました。

- 12B の decoder を分割して低メモリで通す
- image / audio embedder を Core ML 化して multimodal 経路を確認する
- KV cache と endpoint 整備で、実用チャットに少し近づける

という流れです。

ただ、Gemma 4 12B は dense な 12B 級モデルです。iPhone 上で動かせても、速度面ではどうしても厳しいところが残りました。

そこで番外編として、**拡散言語モデル（dLLM）を iPhone で動かす** 実験をしました。

結論から言うと、今回の本命は Core ML 変換ではなく、`llama.cpp` + GGUF でした。`LLaDA-MoE-7B-A1B-Instruct-TD` の `IQ4_XS` GGUF を iPhone 17 実機で動かし、短い英語チャットなら resident session で 1 秒前後の応答まで確認できました。

一方で、品質はまだ普通のチャットアプリというより「かなり速い技術検証」です。英文法の崩れや短い回答の不安定さは残ります。

## 公開リンク

今回のコードと実験メモは GitHub に置いています。

- 実装・スクリプト・記事草案：[lube8163-lab/llada-iphone-dllm](https://github.com/lube8163-lab/llada-iphone-dllm)
- dLLM 実験メモ：[docs/experiment-log.md](https://github.com/lube8163-lab/llada-iphone-dllm/blob/main/docs/experiment-log.md)
- iOS project：`ios/DiffusionProbe/DiffusionProbe.xcodeproj`

モデルについては、今回の最終実験では自前変換モデルを配布していません。既存の公開 GGUF をそのまま利用しています。

- 元モデル：[inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD)
- 使用した GGUF：[mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF](https://huggingface.co/mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF)

Gemma 4 の Core ML 変換済みモデルは Hugging Face に置きましたが、今回の dLLM 側は事情が違います。最終的に使ったのは第三者が公開している GGUF で、こちらで重みを改変したわけではありません。そのため、同じファイルをこちらの Hugging Face に再アップロードするより、上流 GGUF を参照する形にしています。

今後、Core ML 版や独自に変換・加工した GGUF、アプリ用にまとめた model archive を配布する場合は、Gemma 4 と同じように別の Hugging Face model repository に置くのがよいと思います。

## なぜ dLLM なのか

dLLM は autoregressive LLM のように左から 1 token ずつ伸ばすのではなく、マスクされた系列を複数 step で復元していくタイプの言語モデルです。

今回使った `LLaDA-MoE-7B-A1B-Instruct-TD` は、LLaDA 系の MoE 拡散言語モデルです。モデルカードによると、非 embedding 部分で 7.03B parameters、推論時に active になるのは 1.4B parameters とされています。また、TD は Trajectory Distillation の略で、複数 token をより少ない forward で生成するための高速化版です。

スマホ向けに見ると、この性質はかなり魅力的です。

| 観点 | 期待 |
|---|---|
| active params | 7B 全部を毎回 dense に計算しない |
| dLLM | 1 token ずつ出すのではなく、短い系列をまとめて復元できる |
| TD | denoise step を減らして速度を狙える |
| GGUF | `llama.cpp` / Metal の成熟した実行系を使える |

Gemma 4 12B Core ML 実験で見えた「大きなモデルを細かく分割して読むと load/release が支配的になる」という課題に対して、よりオンデバイス向きのモデル構造を試したかった、という位置づけです。

## 最初は Core ML 化を試した

最初から GGUF だけを見ていたわけではありません。RunPod 上で Core ML 変換も試しました。

対象は、`input_ids [1, 64]` を受け取り、各位置の `token_ids` と `confidence` を返す狭い argmax graph です。

結果は次のようなものでした。

| 方式 | 結果 |
|---|---|
| native sparse MoE | PyTorch frontend が `index_add_` に対応できず Core ML 変換失敗 |
| dense-topk patch | 変換成功。ただし全 64 experts を評価して mask するため遅い |
| gather-topk patch | 変換成功。グラフは小さいが、Mac Core ML で 150 秒以上返らず中断 |

つまり、**Core ML に変換できること自体は分かったが、速度目的には合わない** という判断になりました。

この時点で、dLLM でも Core ML が常に最短ルートとは限らない、というのがかなりはっきりしました。

## GGUF / llama.cpp へ切り替える

次に試したのが GGUF です。

今回使った `llama.cpp` には `examples/diffusion` があり、LLaDA 系モデルを通常の autoregressive LLM としてではなく、拡散生成ループとして扱えます。

ローカル Mac M2 での warm forward は、`seq=64` の 64-token forward が約 0.20 秒でした。

| quant | 64-token forward |
|---|---:|
| `Q3_K_M` | 0.206 s |
| `IQ4_XS` | 0.202 s |

diffusion generation では、`IQ4_XS`, `seq=64`, `steps=16`, `block_length=32` が比較的きれいで、生成本体は約 2.5 秒でした。

Mac は iPhone の代わりにはなりませんが、ここで遅いものは iPhone でも厳しいです。逆に、この程度なら実機で試す価値があると判断しました。

## 実装構成

元の実験では、既存の `CoreMLProbe` とは別に `DiffusionProbe` target / scheme を追加しました。公開用にはこの部分だけを切り出し、`ios/DiffusionProbe/DiffusionProbe.xcodeproj` から直接開ける形にしています。

![LLaDA Chat final screenshot](./assets/llada-moe-iphone-chat-final.png)

構成は次のようになっています。

| 項目 | 内容 |
|---|---|
| App | SwiftUI |
| Target / Scheme | `DiffusionProbe` |
| Backend | `llama.cpp` static libraries for `iphoneos` arm64 |
| Accelerator | ggml Metal |
| Bridge | Objective-C++ wrapper around `examples/diffusion/diffusion.cpp` |
| Model | `LLaDA-MoE-7B-A1B-Instruct-TD.IQ4_XS.gguf` |
| Model placement | iOS app data container の `Documents` |
| Chat default | `seq_len=64`, `steps=8`, `block_length=32`, `temperature=0` |
| Fallback | prompt が長いとき `seq_len=128`, `steps>=12` |

`llama.cpp` の通常の iOS XCFramework だけでは `examples/diffusion` の helper が入らないため、アプリ側で `diffusion.cpp` を含む小さなブリッジを持たせています。

また、毎回モデルを load/free すると 6〜7 秒程度の load/context cost が乗るため、アプリプロセス内で `llama_model` と `llama_context` を保持する resident session にしました。

ここで注意したいのは、これは autoregressive LLM の KV cache とは違うという点です。dLLM では毎ターン、短いプロンプトを再 encode して diffusion generation を走らせています。アプリ内の表現としては「resident model/context session」や「workspace reuse」と呼ぶのが近いです。

## 実機環境

| 項目 | 内容 |
|---|---|
| Device | iPhone 17（無印） |
| device identifier | `iPhone18,3` |
| iOS | `26.4.2` |
| GPU log | Apple A19 GPU |
| GGUF quant | `IQ4_XS` |
| GGUF file type | `IQ4_XS - 4.25 bpw` |
| GGUF file size | 3.77 GiB |
| Metal mapped model buffer | 3863.20 MiB |
| CPU mapped model buffer | 163.09 MiB |
| Seq64 compute buffer | 38.875 MiB |
| Seq128 compute buffer | 77.750 MiB |

Xcode のメモリ表示では 130〜170MB 程度に見えることがありましたが、これはモデル全体がその量で済んでいるという意味ではありません。GGUF は `mmap` され、Metal 側にも大きな buffer が確保されます。実際のモデル常駐量を見るには、`llama.cpp` の Metal allocation log の方が参考になります。

## 実機速度

resident session 後の短い turn はかなり速く見えます。

| 入力 | 条件 | generation |
|---|---|---:|
| single prompt | `seq=64`, `steps=8` | 0.832 s |
| `My secret word is orchid.` | turn 1 | 0.809 s |
| `What is my secret word?` | resident turn 2 | 0.775 s |
| `Say hello in exactly five words.` | turn 1 | 0.828 s |
| `What did I ask you to do?` | resident turn 2 | 0.821 s |
| city/food recall | turn 2 fallback `seq=128`, `steps=12` | 1.936 s |

出力は 1 token ずつ streaming しているわけではありません。一定 step の diffusion generation が終わってから文として表示されます。そのため、画面上では「少し待って、パッと出る」ように見えます。

一般的な autoregressive LLM の `tokens/sec` とそのまま比較するのは難しいです。無理に体感値として見るなら、短文応答は 1 秒前後で完了するためかなり軽快です。ただし、生成方式が違うので、厳密な tokens/sec 指標よりも、同じプロンプト・同じ `seq_len`・同じ `steps` で wall time を比較する方が実用的でした。

## チャットとしての品質

うまくいく例では、短い user history を使えます。

```text
User: My secret word is orchid.
User: What is my secret word?
Assistant: Your secret word is orchid.
```

```text
User: Please remember that my favorite city is Kyoto and my favorite food is ramen.
User: What are my favorite city and food?
Assistant: Your favorite city is Kyoto and your favorite food is ramen.
```

一方で、品質はまだ安定しません。

```text
User: What am I testing on this phone?
Assistant: I are testing LLaDA on this iPhone.
```

のような文法崩れは普通に出ます。

また、assistant の壊れた出力を次ターンのプロンプトに入れると自己汚染しやすかったため、現在の chat prompt では recent user messages だけを使っています。assistant の返答は UI には表示しますが、次の生成には直接入れていません。

これは少し不自然ですが、今のモデル品質では安定性のために有効でした。

## 日本語について

今回の `LLaDA-MoE-7B-A1B-Instruct-TD` は、日本語チャット用モデルとしては扱っていません。

モデルカードは英語専用とは書いていませんし、論文側には CMMLU / CEval / KorBench など multilingual に近い評価もあります。ただし、公式の使い方や今回の実機プロンプトは英語中心で、日本語会話の品質を明示的に保証する材料はありませんでした。

日本語対応を本気で見るなら、別候補として `ELYZA-Diffusion-Instruct-1.0-Dream-7B` のような日本語適応済み dLLM を試す方が筋が良さそうです。ただし dense 7B 系になるため、今回の MoE + TD + GGUF ほど速く動くかは別問題です。

## アプリとしての扱い

resident session はアプリプロセス内の状態です。

そのため、アプリを開いたまま短時間 background に戻す程度なら、iOS がプロセスを生かしている限りモデルも残る可能性があります。一方で、ユーザーが app switcher から終了したり、iOS が suspended process を落とした場合は、次回生成時に再 load が必要です。

チャット履歴はモデル常駐とは別に保存しています。つまり、アプリを閉じても会話ログは戻せますが、モデルが温まっているかは別です。

画面録画用には ReplayKit も入れました。iOS 標準キーボードは ReplayKit の録画に入らなかったため、デモ録画中だけアプリ内キーボードを表示しています。

![LLaDA Chat demo keyboard](./assets/llada-moe-iphone-demo-keyboard.png)

## 何が分かったか

Gemma 4 12B Core ML 実験と比べると、今回の dLLM / GGUF ルートはかなり対照的でした。

| 観点 | Gemma 4 12B Core ML | LLaDA-MoE dLLM GGUF |
|---|---|---|
| 目的 | 12B multimodal 経路を低メモリで通す | 速度を優先して dLLM を実機チャット化 |
| 実行系 | Core ML / Core AI | llama.cpp / ggml Metal |
| 主な壁 | bundle load/release と ANE/BNNS 制約 | 品質・プロンプト安定性 |
| 速度感 | 実用チャットには遅い | 短文なら 1 秒前後 |
| 品質 | Gemma 側の知識・マルチモーダル性 | 文法崩れはあるが軽快 |

今回の感触としては、**スマホで速度を出すなら、モデル構造とランタイムが最初からオンデバイス寄りであることがかなり重要**です。

dLLM はまだ普通の LLM アプリとして語るには早いですが、少なくとも「iPhone で拡散言語モデルをリアルタイムに近い体感で動かす」方向には可能性を感じました。

## まとめ

今回の番外編では、Gemma 4 12B Core ML 実験から離れて、LLaDA-MoE 7B A1B Instruct TD を iPhone 上で動かしました。

最終的には Core ML 変換ではなく、`llama.cpp` + GGUF + Metal が当たりでした。

- Core ML 変換は可能だったが、MoE を速く活かす形にはならなかった
- GGUF では `IQ4_XS` が iPhone 17 実機で動いた
- resident session 後の短い英語チャットは 1 秒前後で返る
- dLLM なので、普通の KV cache / tokens/sec とは見方が違う
- 品質はまだ粗く、一般チャットとしては要改善
- モデル重みは既存 GGUF を利用しており、現時点では自前 HF 再配布はしていない

Gemma 4 12B の本編が「大きな multimodal model をどこまで低メモリで通せるか」だったとすると、こちらは「速度を狙うならモデル選びから変えた方がよいのでは」という番外編です。

普通のチャットアプリとしてはまだ荒いですが、iPhone 上で dLLM がこの速度で返ってくるのはかなり面白い結果でした。

## 参考

- [実装・スクリプト：lube8163-lab/llada-iphone-dllm](https://github.com/lube8163-lab/llada-iphone-dllm)
- [inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct-TD)
- [mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF](https://huggingface.co/mradermacher/LLaDA-MoE-7B-A1B-Instruct-TD-GGUF)
- [LLaDA-MoE: A Sparse MoE Diffusion Language Model](https://arxiv.org/html/2509.24389v1)
- [llama.cpp examples/diffusion](https://github.com/ggml-org/llama.cpp/tree/master/examples/diffusion)
- [Gemma 4 12B practical-chat Core ML packages](https://huggingface.co/lube8163/gemma-4-12b-coreml-iphone-practical-chat)
