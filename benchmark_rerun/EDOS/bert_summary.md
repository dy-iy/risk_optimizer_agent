# BERT 下游结果

更新时间 2026-11-28T18:39:50+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| EDOS | [v5](versions/v5/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 3,359 | 33.63% | 48.28% | 48.08% | 47.92% |
| EDOS | [v5](versions/v5/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 3,363 | 33.25% | 50.15% | 50.25% | 49.99% |

<!-- bert-summary-data
{"generated_at": "2026-11-28T18:39:50+08:00", "results": [{"task": "EDOS", "version": "v5", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.33634182396244217, "train_used": 3359, "valid_macro_f1": 0.4827581022033903, "test_accuracy": 0.48075, "test_macro_f1": 0.4791601036639407, "report": "versions/v5/simple_vote/bert_base_cased_results/report.md"}, {"task": "EDOS", "version": "v5", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.3324513401774516, "train_used": 3363, "valid_macro_f1": 0.5014869959465666, "test_accuracy": 0.5025, "test_macro_f1": 0.49987119798440555, "report": "versions/v5/Snorkel/bert_base_cased_results/report.md"}]}
-->
