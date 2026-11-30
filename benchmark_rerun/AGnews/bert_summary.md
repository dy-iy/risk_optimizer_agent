# BERT 下游结果

更新时间 2026-11-28T19:04:21+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AGnews | [v5](versions/v5/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 46,835 | 59.50% | 86.13% | 87.37% | 87.37% |
| AGnews | [v5](versions/v5/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 47,891 | 59.58% | 85.74% | 86.86% | 86.97% |

<!-- bert-summary-data
{"generated_at": "2026-11-28T19:04:21+08:00", "results": [{"task": "AGnews", "version": "v5", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.5949999522844256, "train_used": 46835, "valid_macro_f1": 0.8613477324395862, "test_accuracy": 0.8736666666666667, "test_macro_f1": 0.873734810317714, "report": "versions/v5/simple_vote/bert_base_cased_results/report.md"}, {"task": "AGnews", "version": "v5", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.5957763184432834, "train_used": 47891, "valid_macro_f1": 0.8574166453140218, "test_accuracy": 0.8685833333333334, "test_macro_f1": 0.86974284544582, "report": "versions/v5/Snorkel/bert_base_cased_results/report.md"}]}
-->
