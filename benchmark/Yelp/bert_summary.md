# BERT 下游结果

更新时间 2026-11-17T16:23:05+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yelp | [v4](versions/v4/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 23,030 | 76.98% | 86.60% | 87.84% | 87.71% |
| Yelp | [v4](versions/v4/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 24,594 | 78.73% | 86.53% | 86.89% | 86.88% |

<!-- bert-summary-data
{"generated_at": "2026-11-17T16:23:05+08:00", "results": [{"task": "Yelp", "version": "v4", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.7697673689615422, "train_used": 23030, "valid_macro_f1": 0.8660402392047021, "test_accuracy": 0.878421052631579, "test_macro_f1": 0.8770725624783112, "report": "versions/v4/simple_vote/bert_base_cased_results/report.md"}, {"task": "Yelp", "version": "v4", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.7873362595653932, "train_used": 24594, "valid_macro_f1": 0.8652631205715016, "test_accuracy": 0.8689473684210526, "test_macro_f1": 0.8688165483584738, "report": "versions/v4/Snorkel/bert_base_cased_results/report.md"}]}
-->
