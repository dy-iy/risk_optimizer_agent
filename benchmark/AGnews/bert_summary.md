# BERT 下游结果

更新时间 2026-11-17T22:41:40+08:00。

| 任务 | LF 版本 | 聚合器 | 模型 | 训练数 | LF 验证 Macro-F1 | 验证 Macro-F1 | 测试准确率 | 测试 Macro-F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AGnews | [v4](versions/v4/simple_vote/bert_base_cased_results/report.md) | simple_vote | bert | 53,092 | 60.20% | 82.34% | 84.06% | 84.12% |
| AGnews | [v4](versions/v4/Snorkel/bert_base_cased_results/report.md) | Snorkel | bert | 54,661 | 60.56% | 80.90% | 83.27% | 83.24% |

<!-- bert-summary-data
{"generated_at": "2026-11-17T22:41:40+08:00", "results": [{"task": "AGnews", "version": "v4", "aggregator": "simple_vote", "model": "bert", "lf_valid_macro_f1": 0.6019657023684692, "train_used": 53092, "valid_macro_f1": 0.8233668620292934, "test_accuracy": 0.8405833333333333, "test_macro_f1": 0.8412009472259103, "report": "versions/v4/simple_vote/bert_base_cased_results/report.md"}, {"task": "AGnews", "version": "v4", "aggregator": "Snorkel", "model": "bert", "lf_valid_macro_f1": 0.6055566989246831, "train_used": 54661, "valid_macro_f1": 0.8089563306259855, "test_accuracy": 0.8326666666666667, "test_macro_f1": 0.8324208350528067, "report": "versions/v4/Snorkel/bert_base_cased_results/report.md"}]}
-->
