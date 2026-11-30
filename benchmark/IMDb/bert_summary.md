# BERT 下游结果

更新时间 2026-11-17T15:55:40+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IMDb | [v3](versions/v3/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 5,345 | 39.15% | 82.42% | 83.04% | 82.99% |
| IMDb | [v3](versions/v3/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 5,593 | 40.16% | 82.64% | 83.20% | 83.19% |

<!-- bert-summary-data
{"generated_at": "2026-11-17T15:55:40+08:00", "results": [{"task": "IMDb", "version": "v3", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.39147098391732404, "train_used": 5345, "valid_macro_f1": 0.8242244775943466, "test_accuracy": 0.8304, "test_macro_f1": 0.8298966028104933, "report": "versions/v3/simple_vote/bert_base_cased_results/report.md"}, {"task": "IMDb", "version": "v3", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.4016444161104028, "train_used": 5593, "valid_macro_f1": 0.8263812213929058, "test_accuracy": 0.832, "test_macro_f1": 0.8319272850205913, "report": "versions/v3/Snorkel/bert_base_cased_results/report.md"}]}
-->
