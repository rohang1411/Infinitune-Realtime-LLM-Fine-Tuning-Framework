# Alpaca: tuned vs base, judged pairwise

Judge `microsoft/phi-4`, each prompt judged twice with the answer order swapped; only a verdict that survives the swap is a win.
Answers: preset `alpaca-qwen0.5b`, seed 42, 200 held-out prompts, greedy decoding, at most 256 new tokens.

| prompts | tuned wins | base wins | ties | inconsistent | tuned share of decisive [95% CI] | position consistency | verdict |
|---|---|---|---|---|---|---|---|
| 200 | 54 | 80 | 17 | 49 | 0.403 [0.324, 0.488] | 0.76 | BASE BETTER |

Sign test (tuned vs base wins, ties and inconsistent pairs left out): p = 0.0304. Prompts with a judge refusal: 0.
Judge tokens: {'input': 0, 'output': 0}.

Rules, written in advance: TUNED BETTER if the 95% Wilson interval of the tuned share is above 0.5, BASE BETTER if below, otherwise NO CLEAR DIFFERENCE; the verdict is quotable only if position consistency is at least 70%.
Caveats: one judge model, one seed, one base model size (0.5B). The base answers have no examples in the prompt, so they are the weakest fair baseline; the judge sees the instruction and the two answers, not the dataset's reference answer.
