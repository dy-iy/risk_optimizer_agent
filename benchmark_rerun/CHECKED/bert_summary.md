# BERT 下游结果

更新时间 2026-11-28T18:37:16+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CHECKED | [v4](versions/v4/simple_vote/bert_base_chinese_results/report.md) | simple_vote | bert | 685 | 84.53% | 75.41% | 98.59% | 80.89% |
| CHECKED | [v4](versions/v4/Snorkel/bert_base_chinese_results/report.md) | Snorkel | bert | 687 | 72.18% | 46.06% | 97.41% | 49.34% |

<!-- bert-summary-data
{"generated_at": "2026-11-28T18:37:16+08:00", "results": [{"task": "CHECKED", "version": "v4", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.8453290681831644, "train_used": 685, "valid_macro_f1": 0.7541353842397607, "test_accuracy": 0.9858823529411764, "test_macro_f1": 0.8089028776978417, "report": "versions/v4/simple_vote/bert_base_chinese_results/report.md"}, {"task": "CHECKED", "version": "v4", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.7217778351180493, "train_used": 687, "valid_macro_f1": 0.46055979643765904, "test_accuracy": 0.9741176470588235, "test_macro_f1": 0.4934445768772348, "report": "versions/v4/Snorkel/bert_base_chinese_results/report.md"}]}
-->
