# kageinv — KAGE 逆编译实验

从 KAGE 渲染出的矢量/点阵图反推 KAGE 表达式。研究文档见
[`../docs/2026-12-03-kage-inverse.md`](../docs/2026-12-03-kage-inverse.md)。

## 结论摘要

- **原始字符串 100% 不可恢复**：类型别名 `1` vs `101` vs `1001`、笔画顺序、部品展开、
  自动调整高位、0.1 栅格化都会产生多对一。多解时 normalize 到任意一个代表即可。
- **渲染等价 100% 可达**：只返回经过真实引擎逐多边形/逐像素验证的表达式；
  验证不通过就拒答。覆盖率另计。
- **Buhin-first**：97.5% 的字形有顶层 `99`，71.4% 是纯部品，69.7% 是单 identity 部品。
  恢复部品树比铺平笔画更短、更容易、更接近真实写法。

## 实验

```powershell
# 1. 别名审计：渲染 6 万个无部品字形并哈希轮廓
node kageinv/render_dump.cjs temp/dump/dump_newest_only.txt 0 kageinv/ambiguity.json

# 2. 抽取轴对齐、全 type-1 的基准（5726 个）
python kageinv/extract_axis1.py temp/dump/dump_newest_only.txt kageinv/axis1.jsonl

# 3. 9 个手选字形的精确反解
node kageinv/invert_lines.cjs

# 4. 批量反解前 100 个
node kageinv/invert_batch.cjs kageinv/axis1.jsonl 100

# 5. 部品统计
python kageinv/buhin_stats.py temp/dump/dump_newest_only.txt

# 6. 部品块可识别性
python kageinv/extract_buhin_sample.py
node kageinv/buhin_probe.cjs

# 7. 单部品盲恢复（Chamfer + placement）
node --max-old-space-size=8192 kageinv/minimal_grid.cjs 20000 500

# 8. 多部品装配（已知名）
node kageinv/multi_search.cjs

# 9. 盲多部品装配
python kageinv/extract_multi_roots.py
node kageinv/multi_blind.cjs kageinv/multi_sample.json kageinv/multi_roots.txt 20

# 并行 + 每根超时（batch 加速）
node kageinv/parallel_roots.cjs kageinv/multi_sample.json kageinv/multi_roots.txt 10 kageinv/multi_blind.cjs 120000
```

实测结果：

| 实验 | 结果 |
|---|---|
| 60,435 个无部品字形 | 57,927 个不同无序轮廓；51 组不同字符串同轮廓；17 组仅顺序不同 |
| 9 个全直线字形 | 9/9 精确重渲染 |
| 前 100 个轴对齐 type-1 | 62/100 精确重渲染，0 误接受；失败来自跨笔画自动调整 |
| 全量 dump 部品 | 97.5% 有顶层 `99`；71.4% 纯部品；69.7% 单 identity |
| 20 个复合部品块 | 4/21 精确；最近邻 top-1 20/21、top-5 21/21（检索容易，精确难） |
| 单部品 identity（cost=1） | 176/176 = 100% |
| 单部品任意 placement（已知名） | 169/174 = 97.1% |
| 单部品盲恢复（20k 索引，只看轮廓） | **433/433 = 100%**（0 误接受） |
| 单部品盲恢复（45k 索引） | 454/460 = 98.7%（稀有部品检索变难） |
| 多部品装配（已知名，2~4 块） | 9/10 精确；唯一失败带 stretch |
| 盲多部品装配（2~3 块） | **50/50 = 100%**；部品名 top-1 38/50 |
| 独立随机 1~3 块基准 | **20/20 = 100%**；top-1 14/20 |
| 第二轮独立 1~3 块 | **10/10 = 100%** |
| 第二轮独立 `0` 变换 | **9/9 = 100%** |
| 最新 dump 1~3 块 | **20/20 = 100%** |
| 最新 dump `0` 变换 | **10/11 = 90.9%** |
| 盲多部品装配（4 块） | **9/10 = 90%**；ICP + 逐块 exact-signature |
| 盲多部品装配（5~6 块） | 暂不可跑：组合搜索 >10 分钟 |
| 位图单部品探针（32/64/128/256） | 16%；17.2%；33.3%；**45.2%（42/93，矩匹配）** |

## 文件

- `engine.cjs` — 固定 kage-editor Mincho 参数的前向 oracle
- `render_dump.cjs` — dump 流式过滤 + 引擎渲染 + 轮廓哈希
- `extract_axis1.py` — 轴对齐 type-1 基准抽取
- `invert_lines.cjs` — 逐笔画候选枚举 + 联合 DFS + 整字验证
- `invert_batch.cjs` — 标定偏移的批量版（更快，覆盖更低）
- `buhin_stats.py` — 部品使用统计
- `extract_buhin_sample.py` — 部品闭包样本抽取
- `buhin_probe.cjs` — 部品块识别 + 检索排名
- `buhin_recover.cjs` — bbox 直接反演 placement
- `buhin_recover_search.cjs` — placement 坐标下降（负结果）
- `minimal_single.cjs` — 单部品 identity / placement（cost=1）
- `minimal_blind.cjs` — 单部品盲恢复（笔画数 + Chamfer + 整数搜索）
- `minimal_grid.cjs` — 单部品盲恢复（Chamfer 排序 + placement；20k 索引 100%）
- `multi_search.cjs` — 多部品装配（已知名，Chamfer 下降 + 精确收尾）
- `multi_blind.cjs` — 盲多部品装配（检索 top-2 + 组合验证）
- `raster_probe.cjs` — 位图单部品可行性探针（256 下 45.2%）
- `transform_probe.cjs` — `0` 变换的逆（开卷，18/19）
- `transform_blind.cjs` — `0` 变换的完全盲解（19/19）
- `type1_probe.cjs` — type-1 任意角度笔画反演（整字 19%）
- `noop_probe.cjs` — `0:0:0:0` no-op strip 验证（100/100）
- `coverage_audit.py` — 最终覆盖率审计（产出 `coverage.json`）
- `parallel_roots.cjs` — 一根一进程并行 + 超时（batch 加速）
- `extract_transform_roots.py` — 变换字形根抽取
- `extract_multi_roots.py` — 抽取多部品根 + 闭包

## 加速

- `multi_blind.cjs` 两阶段：先 `solveFast`（ICP + 短坐标下降）跑所有 combo，失败才进昂贵搜索；
- `parallel_roots.cjs`：一根一进程，10 workers，默认 120s/根超时，避免病态根阻塞 batch。

最新 dump 实测：

| 样本 | 时间 | 结果 |
|---|---:|---:|
| 纯 buhin 1~3，20 根 | 10.4s | 20/20 |
| `0` 变换，11 个有效根 | 24.0s | 10/11 |
| 4 块，10 根 | 122s | 6/10（4 个超时） |

4 块此前顺序 >30 分钟无结果；现在 2 分钟有界完成，约 15× 提速。

更大批量（最新 dump，20 workers，60s/根超时）：

| 类别 | 样本 | 精确 | 超时 | 墙钟 |
|---|---:|---:|---:|---:|
| 纯 1~3 | 499 | 456 (91.4%) | 42 | 435s |
| `0` 变换 | 81 | 71 (87.7%) | 10 | 118s |
| 4 块 | 50 | 13 (26%) | 37 | 140s |

全量 2.1M 在 28 核上粗估约 **2~3 周**；单机全量不现实，瓶颈是超时根而不是吞吐。

## 覆盖率地图（按顶层表达式类别）

最新 dump：2026-12-03（2,099,539 字形）。

| 类别 | 占比 | 当前能力 |
|---|---:|---|
| 纯 buhin 1~3 块 | 80.49% | 100%（采样） |
| buhin + 1 个 `0` 变换 | 9.82% | **100%（19/19，盲解）** |
| 纯 buhin 4 块 | 0.52% | 90% |
| 纯 buhin 5+ 块 | 0.86% | 0% |
| 其余（真实 stroke / 纯笔画 / 多块变换） | 8.13% | 部分：type-1 探针 19% |

加权约 **90.96%** 的字形已被覆盖（审计：`coverage_latest.json`）。3,947 个 `0:0:0:0` no-op 可直接 strip 成纯 buhin（100/100 渲染等价）。

## 依赖

使用 `D:/Github/kage-editor/node_modules/@kurgm/kage-engine`（GPL-3.0）作为
唯一渲染真值。`engine.cjs` 把 Mincho 参数固定为 kage-editor 的默认值
（`kMinWidthT=3.6, kMinWidthY=1.2, kWidth=3, kKakato=1.8`），所有实验都应在
同一套参数下比较。研究用途；产品化需注意许可证。

## 下一步

1. 建 928k 部品索引（归一化轮廓 + 描述子 + 频率）；
2. 顶层 `99` 切块 + placement/stretch 反演；
3. 部品装配 + 整字验证 + 调整定点；
4. 失败块回退笔画反演；
5. 合并轮廓与位图路径。
