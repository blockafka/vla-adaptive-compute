# lerobot_eval：视觉缓存记录与耗时统计

对应 `src/lerobot/scripts/lerobot_eval.py` 第 363–404 行。这段代码在动作块推理完成后，记录视觉刷新和理想分配的信息；刷新比例和动作已经由模型选好。

它位于 `if measure_chunk:` 中，只在需要生成新动作块且启用动作块计时时执行。

## 1. 取得模型与缓存（363–366 行）

```python
model = getattr(policy, "model", None)
cache = getattr(model, "visual_cache", None)
if cache is not None and getattr(policy.config, "visual_cache_ranked_refresh", False):
    ranking = cache["ranking"]
```

- **363 行**：从 `policy` 取得模型。
- **364 行**：从模型取得视觉缓存。
- **365 行**：检查缓存是否存在，以及是否开启排序刷新；两个条件都满足才继续记录。
- **366 行**：从缓存取出当前动作块的排序和选择结果 `ranking`。全刷新时它为 `None`。

`getattr(obj, "name", None)` 表示取得属性；属性不存在时返回 `None`。

## 2. 记录刷新情况（367–380 行）

- **367–368 行**：建立 `record`，写入任务、回合、动作块编号 `chunk_id` 和最大年龄 `max_age`。
- **369–371 行**：如果 `ranking is None`，记录为全刷新；刷新数是有效视觉 token 数，目标和实际比例均为 1.0。
- **372–373 行**：否则，将 `ranking` 中的张量从 GPU 移到 CPU，并转成列表后加入 `record`。
- **374–375 行**：统计选中刷新的位置数 `refreshed` 和有效视觉位置数 `valid_count`。其中 `selected` 是选中的位置，`positions` 是有效视觉位置。
- **376 行**：取得目标刷新比例 `target_ratio`：启用视觉理想分配时取其选择结果，否则此处记为 0.5。
- **377–378 行**：记录是否全刷新、目标比例、刷新数，并计算实际刷新比例：

```python
refreshed = len(record["selected"])
valid_count = len(record["positions"])
actual_ratio = refreshed / valid_count
```

`actual_ratio` 是实际比例；年龄规则可能使实际刷新数超出目标。

- **379–380 行**：以追加方式写入 `visual_ranking.jsonl`，每行是一条 JSON 记录。

## 3. 整理理想分配结果（381–385 行）

- **381 行**：判断是否设置了视觉理想分配阈值；设置后才记录理想分配结果。
- **382 行**：建立 `oracle` 字典，写入任务、回合和 `chunk_id`。
- **383 行**：把 `model.visual_oracle` 中当前动作块的分配结果加入字典。
- **384–385 行**：补充视觉误差阈值和实际刷新比例。

## 4. 估算单分支耗时（386–402 行）

`elapsed_ms` 是实际动作块耗时，其中包含理想分配器尝试多个候选的开销。这里估算只执行选中分支的耗时：

**386–392 行：联合理想分配。** 设置了动作误差阈值时，记录动作阈值和实际动作块耗时，然后估算单分支耗时：

```python
estimated_latency_ms = (
    elapsed_ms - oracle_ms + noise_ms
    + selected_prefix_ms + selected_action_ms
)
```

从实际耗时减去整个理想分配过程，再加回噪声准备、选中比例的前缀计算和选中步数的动作迭代。

**393–394 行：仅视觉理想分配的首个动作块。** 因为没有比较不同视觉比例，直接将 `elapsed_ms` 作为估算耗时。

**395–401 行：仅视觉理想分配的后续动作块。** 先在候选比例 `(0.25, 0.5, 0.75, 1.0)` 中找到选中比例的下标 `chosen`，再减去理想分配过程的耗时，加回噪声准备和选中视觉候选的耗时 `candidate_ms[chosen]`。

**402 行**结束上面的多行计算表达式。

这里得到的是**估算值**，不是只运行一个分支的实测耗时。

## 5. 写入结果（403–404 行）

将 `oracle` 追加到 `visual_oracle.jsonl`，每行对应一个动作块，供后续统计选择比例、误差和耗时。
