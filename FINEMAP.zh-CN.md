# dmQTL-FM 使用说明

dmQTL-FM 是 dmQTL 的实验性精细定位功能。它利用同一基因各 PAS 的联合计数和供体基因型，估计每个变异的后验纳入概率（PIP）。仅有联合检验的 P 值无法重建各 PAS 的变化方向及变异之间的协方差。

安装后，在源码目录运行 `python examples/run_finemap.py` 即可离线试用。示例使用模拟数据，打印结果后清理临时文件。实际研究中可直接传入 `run_dmqtl()` 返回的对象。

```python
from dmqtl import run_finemap

fm = run_finemap(summary, pas_order_path="pas_order.tsv", n_workers=4)
print(fm.genes_path, fm.variants_path, fm.credible_sets_path)
```

顺序文件以制表符分隔，包含 gene_id、pas_id 和 rank。每个基因按转录方向从 5′ 到 3′ 编正整数序号，不能重复，负链按基因组坐标降序排列。已确认映射表顺序正确时，可用 `pas_map_is_ordered=True` 替代顺序文件。

已有扫描文件时，参见[命令行示例和数学推导](FINEMAP.md)。需保留原供体矩阵、协变量、eGenes 表和完整 cis 检验表。程序重新估计零模型精度，无需重复置换。仅解读 status 为 ok 的基因。旧文件的 beta_warning 为 NA 时，警告状态未知。

输出包括基因质控表、变异 PIP 表及 95% 可信集合表。cs 为 0 表示未分入集合。可信集合在模型下至少有 95% 的后验概率包含一个活跃变异。稳定拟合也可能没有可信集合。高 PIP 不能单独证明因果关系。

研究版在六类细胞各抽取四个原始稳定拟合基因复验，24 项均通过。此结果衡量实现一致性，不涵盖特殊补算或独立队列。模拟中双信号找全率为 20.92%，弱信号仍可能漏检。
