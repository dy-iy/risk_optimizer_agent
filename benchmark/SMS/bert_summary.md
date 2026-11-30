# BERT 下游结果

更新时间 2026-11-17T15:35:31+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| benchmark | [v5](versions/v5/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 3,988 | 94.86% | 96.88% | 99.00% | 97.77% |
| benchmark | [v5](versions/v5/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 3,988 | 94.86% | 96.76% | 99.00% | 97.77% |

<!-- bert-summary-data
{"generated_at": "2026-11-17T15:35:31+08:00", "results": [{"task": "benchmark", "version": "v5", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.9486151134349345, "train_used": 3988, "valid_macro_f1": 0.9688498473642522, "test_accuracy": 0.99, "test_macro_f1": 0.9777498909744657, "report": "versions/v5/simple_vote/bert_base_cased_results/report.md"}, {"task": "benchmark", "version": "v5", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.9486151134349345, "train_used": 3988, "valid_macro_f1": 0.967553837453996, "test_accuracy": 0.99, "test_macro_f1": 0.9777498909744657, "report": "versions/v5/Snorkel/bert_base_cased_results/report.md"}]}
-->
