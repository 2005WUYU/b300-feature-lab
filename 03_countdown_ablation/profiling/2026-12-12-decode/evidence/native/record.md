# 4B单词解码的本卡MLP

2026-12-12T15:21:58.313566+00:00，NVIDIA B300 SXM6 AC，CUDA13.0，CUTLASS4.6.2。
两版cuBLASLt独立投影，逻辑64行，种子2026，每图64次。

单独投影的搜索和数值检查见对应子目录。

|投影|算法|中位数/μs|
|---|---|---:|
|gate|lt130101_default|3.802|
|gate|lt130101_tuned|3.481|
|gate|lt130101_pad_default|3.883|
|gate|lt130101_pad_tuned|3.577|
|gate|lt131100_default|3.068|
|gate|lt131100_tuned|3.064|
|gate|lt131100_pad_default|3.608|
|gate|lt131100_pad_tuned|3.481|
|gate|k64_cta1|5.234|
|gate|k96_cta1|5.182|
|down|lt130101_default|3.651|
|down|lt130101_tuned|3.322|
|down|lt130101_pad_default|3.706|
|down|lt130101_pad_tuned|3.417|
|down|lt131100_default|2.947|
|down|lt131100_tuned|2.972|
|down|lt131100_pad_default|3.518|
|down|lt131100_pad_tuned|3.327|
|down|k64_cta1|4.994|
|down|k96_cta1|4.918|
