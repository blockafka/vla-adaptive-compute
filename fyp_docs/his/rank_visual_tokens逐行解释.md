# `rank_visual_tokens()` 逐行解释

对应代码：`src/lerobot/policies/pi05/modeling_pi05.py` 中的 `PI05Pytorch.rank_visual_tokens()`。

这个函数给**有效视觉 token 排序**：分数越高，越优先刷新。它本身不决定刷新比例，也不更新 KV。刷新比例由调用它的代码决定。

## 输入和形状

先约定几个符号：`L` 是整个 prefix 的长度，`I` 是其中视觉部分的长度，`D` 是特征维度，`N` 是有效视觉 token 数量。当前只支持 batch size 为 1。

例如，结构检查中有三路相机，每路 256 个位置，因此 `I = 768`；其中两路有效，因此 `N = 512`。`I` 包含空相机的无效位置，`N` 不包含。

```python
def rank_visual_tokens(self, embeddings, pad_mask, image_length):
```

- `embeddings`：当前观测的完整 prefix 特征，形状为 `[1, L, D]`；前 `image_length` 个位置是视觉特征。
- `pad_mask`：prefix 的有效位置掩码，形状为 `[1, L]`；`True` 表示有效，`False` 表示填充或无效位置。
- `image_length`：视觉部分的总长度，即上面的 `I`。

```python
"""Rank valid positions using cached last-layer attention and refresh anchors."""
```

函数说明：利用缓存的末层注意力和上次刷新时保存的特征，对有效视觉位置排序。

## 取出缓存和有效位置

```python
cache = self.visual_cache
```

获取历史视觉缓存。后面会从中读取上次刷新的特征、历史注意力和年龄，并把本次排序结果存回去。调用本函数之前，首个动作块已经建立缓存。

```python
valid = pad_mask[0, :image_length]
```

`[0, ...]` 取 batch 中第一个样本；`:image_length` 只取视觉部分。得到形状 `[I]` 的布尔掩码。

```python
positions = torch.nonzero(valid, as_tuple=True)[0]
```

找出 `valid` 中所有 `True` 的位置编号，得到形状 `[N]`。例如 `valid = [True, False, True]`，得到 `positions = [0, 2]`。这些编号对应 prefix 中的视觉位置，后续只对这些位置打分和排序。

## 信号一：自身特征变化

```python
change = (embeddings[0, :image_length].float() - cache["anchor"][0].float()).norm(dim=-1)
```

逐个视觉位置比较两份特征：

1. `embeddings[0, :image_length]`：当前视觉特征，形状 `[I, D]`。
2. `cache["anchor"][0]`：每个位置**上一次被刷新时**保存的视觉特征，形状 `[I, D]`；不同位置的刷新时间可能不同。
3. `.float()`：将参与计算的特征转为 `float32`。
4. 相减后 `.norm(dim=-1)`：沿特征维度计算 L2 距离，每个位置得到一个数。

结果 `change` 的形状为 `[I]`。数值越大，说明当前位置的当前特征与它的刷新锚点差异越大。

## 信号二：上下文变化

```python
image_attention = cache["image_attention"].float().clone()
```

取出缓存的末层 image-image 注意力，转为 `float32` 并复制，形状 `[I, I]`。行是查询位置，列是被关注的位置；复制后修改不会直接改变缓存。

```python
image_attention[:, ~valid] = 0
```

`~valid` 表示无效视觉位置。将这些位置对应的**列**置零，使无效位置不会作为被关注的对象参与后面的加权计算。无效的查询行之后也不会进入 `signals`。

```python
image_attention.fill_diagonal_(0)
```

把对角线置零，即排除每个位置关注自身的权重。这样上下文变化只聚合**其他有效视觉位置**的变化；自身变化已由 `change` 单独表示。

```python
context = image_attention @ change
```

矩阵乘向量：对每个查询位置，用它关注其他位置的权重，乘以那些位置的 `change`，再求和。输出形状 `[I]`。

例如位置 A 对 B、C 的权重分别为 0.2、0.3，两者的 `change` 分别为 2、4，则 A 此时的值为 `0.2 × 2 + 0.3 × 4 = 1.6`。

```python
context = context / image_attention.sum(dim=-1).clamp_min(1e-12)
```

`sum(dim=-1)` 计算每一行剩余注意力权重之和，形状 `[I]`；相除后得到加权平均。`clamp_min(1e-12)` 将分母下限设为一个很小的正数，避免除零。若某行没有剩余权重，该行结果为 0。

接上面的例子，A 的 `context = 1.6 / (0.2 + 0.3) = 3.2`。注意这里使用的是**缓存的历史注意力**，不是当前完整前向重新计算的注意力。

## 信号三、四：文本关联度和年龄

```python
relevance = cache["text_attention"].float()
```

读取历史末层中有效非视觉查询位置对各视觉位置的平均注意力，转为 `float32`，形状 `[I]`。值越大，表示该视觉位置在这份历史注意力中受到更多关注。

这里变量名叫 `text_attention`，但当前输入中的文本还包含实时机器人状态的文本表征，因此不能简单理解为只来自任务描述。

```python
age = cache["age"][0].float()
```

取出每个视觉位置的缓存年龄，转为 `float32`，形状 `[I]`。每经过一次部分刷新，未刷新的有效位置年龄加 1，被刷新的位置归零；年龄越大，表示连续更多动作块未刷新。

## 四个信号归一化并排序

```python
signals = torch.stack((change, context, relevance, age))[:, positions]
```

先将四个 `[I]` 向量按顺序堆叠成 `[4, I]`，再用 `positions` 只保留有效位置，得到 `[4, N]`。四行依次是：自身特征变化、上下文变化、文本关联度、年龄。此时保存的是**原始值**。

```python
low = signals.amin(dim=1, keepdim=True)
```

对每一行分别求最小值，即在所有有效视觉位置中找到每个信号的最小值。`keepdim=True` 保留维度，结果形状 `[4, 1]`，方便后续对每行计算。

```python
span = signals.amax(dim=1, keepdim=True) - low
```

对每个信号计算最大值减最小值，结果形状 `[4, 1]`，表示该信号在本次有效位置中的取值范围。

```python
normalized = (signals - low) / span.clamp_min(1e-12)
```

每个信号分别做最小—最大归一化，结果形状 `[4, N]`。例如某行原始值为 `[2, 4, 6]`，归一化后为 `[0, 0.5, 1]`。如果某行所有值相同，分子全部为 0，分母下限避免除零，该行结果也全部为 0。

```python
score = normalized.mean(dim=0)
```

对每个位置的四个归一化信号取平均，得到形状 `[N]` 的综合分数。当前四项权重相同，各占 25%。

```python
order = torch.argsort(score, descending=True, stable=True)
```

按综合分数从高到低排序，得到的是 `score` 中的**下标**，不是直接得到 prefix 位置编号。`stable=True` 表示分数相同的位置保持它们在 `positions` 中的先后顺序。

例如 `positions = [0, 2, 5]`，`score = [0.2, 0.9, 0.5]`，则 `order = [1, 2, 0]`，对应的实际位置顺序是 `[2, 5, 0]`。

## 保存和返回结果

```python
cache["ranking"] = {
    "positions": positions,
    "signals": signals,
    "score": score,
    "order": positions[order],
}
```

把排序信息存入缓存，便于检查和记录：

- `positions`：所有有效视觉位置，按原位置顺序排列。
- `signals`：四项原始信号，列顺序对应 `positions`。
- `score`：综合分数，顺序对应 `positions`。
- `order`：`positions[order]` 将排序下标转换为实际位置编号，按分数从高到低排列。

```python
return positions[order]
```

返回按优先级从高到低排列的有效视觉位置编号。

## 调用方如何使用排序

`sample_actions()` 根据刷新比例计算目标数量，并先选择年龄达到 `visual_cache_max_age` 的有效位置，再从其余位置中按排名补足。例如 512 个有效位置、目标比例 25%，目标数量为 128；若有 20 个必须刷新，就再从其余位置中选择排名前 108 个；若必须刷新的位置超过 128 个，则全部刷新。本次选择的位置按编号升序保存为 `ranking["selected"]`，强制刷新的位置保存在 `ranking["forced"]`。

排序输入的注意力来自历史缓存：首次全刷新时捕获；后续部分刷新时，image-image 注意力只更新被刷新的查询行，其余行沿用历史值。这是当前实现的近似方式。
