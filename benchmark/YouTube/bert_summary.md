# BERT 下游结果

更新时间 2026-11-17T15:39:43+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| YouTube | [v5](versions/v5/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 977 | 95.20% | 95.80% | 94.00% | 93.96% |
| YouTube | [v5](versions/v5/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 997 | 95.20% | 94.95% | 94.80% | 94.75% |

<!-- bert-summary-data
{"generated_at": "2026-11-17T15:39:43+08:00", "results": [{"task": "YouTube", "version": "v5", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.9520453500842654, "train_used": 977, "valid_macro_f1": 0.9579802507178374, "test_accuracy": 0.94, "test_macro_f1": 0.9395736315441756, "report": "versions/v5/simple_vote/bert_base_cased_results/report.md"}, {"task": "YouTube", "version": "v5", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.9520453500842654, "train_used": 997, "valid_macro_f1": 0.9494949494949495, "test_accuracy": 0.948, "test_macro_f1": 0.9474747474747475, "report": "versions/v5/Snorkel/bert_base_cased_results/report.md"}]}
-->
