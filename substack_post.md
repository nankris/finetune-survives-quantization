TITLE: Does a fine-tune survive 4-bit quantization? At Q4, mine kept 104% of its gain
SUBTITLE: I fine-tuned Qwen3-8B on AG News and quantized it four ways. The news-task gain survived Q4, but math took a small hit and Q3 broke my hypothesis.

A common worry: you fine-tune a model, then squeeze it to 4 bits for serving, and the gain disappears. I wanted to measure it. My preregistered claim was that the fine-tuned model would keep at least 95% of its gain at Q8 and Q4, and less than 80% at Q3.

Verdict: DISPROVEN for the full hypothesis. Q4_K_M retained 104.3% of the gain (95% CI 96.7 to 112.3), which passes. Q8_0 was inconclusive. And Q3_K_M retained 129.7% (CI 117.1 to 144.1), the opposite of my prediction that it would drop below 80%.

[IMAGE table.png]

Setup

Model: Qwen/Qwen3-8B. I trained a QLoRA adapter (rank 16, alpha 32, all seven attention and MLP projection types) for one epoch on 8,000 AG News articles, with seed 49 and learning rate 2e-4. That is 43,646,976 trainable parameters and 65.4 training minutes. I merged it into the original BF16 model, then quantized the base and the merged model separately to GGUF Q8_0, Q4_K_M and Q3_K_M, plus bitsandbytes NF4.

GPU: one NVIDIA L4 on Colab, about 4.16 CU. The whole experiment took 172 minutes against my estimate of 210.

Every precision was scored on the same 1,000 AG News test articles. Gain is fine-tuned accuracy minus base accuracy, in points. Retention is that gain divided by the BF16 gain. Intervals use 10,000 paired bootstrap resamples.

Results

At BF16, accuracy went from 70.2% to 91.1%, a gain of +20.9 points (CI 18.2 to 23.7).

At Q8_0 the gain was +20.4 [17.7, 23.2], which is 97.6% retained [93.5, 101.6]. The interval crosses my 95% line, so inconclusive.

At Q4_K_M the gain was +21.8 [18.9, 24.8], 104.3% retained [96.7, 112.3]. That is above 95% with the whole interval, so this part is PROVEN.

At Q3_K_M the gain was +27.1 [24.1, 30.2], 129.7% retained [117.1, 144.1]. NF4 was a similar story at 128.7%.

Retention above 100% needs a careful reading. The fine-tuned model barely moved: 91.1% at BF16, 90.6% at Q4 and 90.4% at Q3. What changed is the base model. Its accuracy dropped from 70.2% at BF16 to 68.8% at Q4 and 63.3% at Q3, which makes the gap between base and fine-tuned grow. So the fine-tune held up well, and the quantized base got worse. Retention is a ratio of differences, and it can mislead like this.

[IMAGE gain_retention.png]

Size and speed

Weight files: 16.38 GB at BF16, 8.71 GB at Q8_0, 5.03 GB at Q4_K_M, 4.12 GB at Q3_K_M and 6.07 GB for NF4. Single-request decoding for the fine-tuned model ran at 14.8 tokens per second in BF16, 47.4 at Q4_K_M and 51.8 at Q3_K_M. NF4 was slower than BF16 at 10.2. These are single timed runs on different runtimes (llama.cpp for GGUF, Transformers for BF16 and NF4), so treat them as descriptive.

[IMAGE size_speed_guard.png]

The math guard

I also ran 200 GSM8K problems to check general skill. The fine-tuned model scored 91.0% at BF16 and 87.5% at Q4_K_M (change -3.5 points, CI -7.0 to 0.0). At Q3_K_M it scored 83.0% (change -8.0, CI -12.5 to -3.5). So preserving the news-task gain did not preserve every score. Compression cost some math ability, and the cost grows as the bits shrink.

Verdict

DISPROVEN for the full hypothesis, PROVEN for the Q4 part, INCONCLUSIVE for Q8. My summary: for this model and task, Q4 keeps the fine-tuning gain, but Q3 does not fall off the way I expected on the task itself. It falls off on math.

Caveats

One training seed, one model and one task. The intervals describe test-item sampling, not retraining variability. BF16 and NF4 run in Transformers while GGUF runs in llama.cpp, and I did not evaluate a BF16 GGUF control, so runtime effects are mixed in with quantization effects. The GSM8K guard has only 200 problems and a 256-token cap, and changes in answer length affect the score. Each threshold uses its own nominal 95% interval with no multiple-comparison adjustment. Public benchmarks may have appeared in pretraining.

What to try next

Repeat with several training seeds, add a BF16 GGUF control, and test a harder task than AG News where the gain is smaller and retention is less likely to blow past 100%.

All code and per-item generations are in the experiment folder. If you want more measured tests like this, subscribe to Tech in General.
