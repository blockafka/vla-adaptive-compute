# `oracle_visual_actions` 模块拆解

源码：`src/lerobot/policies/pi05/modeling_pi05.py` 中的 `PI05Policy.oracle_visual_actions`。

## 这个函数做什么

对当前观测，分别尝试 25%、50%、75%、100% 的视觉 token 刷新比例，以 100% 刷新生成的动作作为参考，选择动作 MSE **严格小于视觉阈值**的最小比例；都不满足时选择 100%。

这个函数只选择视觉刷新比例，不选择动作迭代步数。每个候选的动作推理按模型配置的迭代步数运行。

在当前调用流程中，首块没有历史缓存，外层直接执行全刷新，不调用本函数；从有历史缓存的动作块开始才调用本函数。

## 1. 输入和设备

- `images`、`img_masks`：预处理后的图像和相机有效性掩码。
- `tokens`、`masks`：任务文本 token 和有效性掩码。
- `noise`：动作去噪初始噪声；为 `None` 时由本函数生成。
- `action_dim`：实际有效动作维度，用于计算误差。
- `model_inputs`：其他模型输入，例如机器人状态。

`device = tokens.device` 用于确定 GPU 同步和生成噪声的设备。

## 2. 定义同步并启动计时

```python
def synchronize():
    if device.type == "cuda":
        torch.cuda.synchronize(device)

synchronize()
oracle_start = time.perf_counter()
```

GPU 的计算通常异步执行，`synchronize()` 等待指定设备上已提交的计算完成。先同步再开始计时，可以避免把此前尚未完成的 GPU 操作计入本次理想分配耗时。

## 3. 准备候选比例、历史缓存和噪声

```python
ratios = (0.25, 0.5, 0.75, 1.0)
previous_cache = self.model.visual_cache
if noise is None:
    shape = (tokens.shape[0], self.config.chunk_size, self.config.max_action_dim)
    noise = self.model.sample_noise(shape, tokens.device)
synchronize()
noise_ms = (time.perf_counter() - oracle_start) * 1000
```

`previous_cache` 是上一动作块提交的视觉缓存。若没有传入噪声，就生成一份；四个候选都使用同一份噪声，减少比较中的随机差异。

噪声形状依次是批大小、动作块长度、模型内部最大动作维度。`noise_ms` 从 `oracle_start` 开始计时，除了可能发生的噪声生成，还包含这一小段准备和同步开销；传入已有噪声时也会记录这段时间。

## 4. 逐个计算四个视觉候选

```python
candidates = []
candidate_ms = []
try:
    for ratio in ratios:
        self.model.visual_cache = deepcopy(previous_cache)
        synchronize()
        candidate_start = time.perf_counter()
        actions = self.model.sample_actions(
            images, img_masks, tokens, masks, noise=noise,
            visual_refresh_ratio=ratio, **model_inputs,
        )
        synchronize()
        candidate_ms.append((time.perf_counter() - candidate_start) * 1000)
        candidates.append((actions, self.model.visual_cache))
finally:
    self.model.visual_cache = previous_cache
```

每个比例都从 `previous_cache` 的深拷贝出发，使用相同的观测和噪声，完整运行 `sample_actions`，得到该比例的动作和更新后的视觉缓存。

`candidate_ms` 按比例顺序保存各候选的计算时间，计时范围从复制缓存之后开始，覆盖 `sample_actions`，包含视觉前缀和动作推理。`candidates` 保存每个候选的动作和缓存。

深拷贝避免一个候选影响另一个候选；`finally` 在循环结束或出错时恢复原来的历史缓存，直到后面选定候选才提交新缓存。

## 5. 计算各候选的动作误差

```python
reference = candidates[-1][0][:, :self.config.n_action_steps, :action_dim].float()
errors = [
    (actions[:, :self.config.n_action_steps, :action_dim].float() - reference)
    .square().mean().item()
    for actions, _ in candidates
]
```

`candidates[-1][0]` 是最后一个候选，也就是 100% 刷新的动作结果。只取实际要执行的前 `n_action_steps` 个动作和有效的 `action_dim` 个维度作为参考。

每个候选取同样的部分，转成 `float32` 后与参考相减、平方、求平均，得到动作 MSE。`errors` 与 `ratios` 一一对应，最后一项是全刷新结果与自身的误差。随后检查误差是否为有限值，出现 NaN 或无穷大时直接报错。

## 6. 选择比例并提交缓存

```python
chosen = next((i for i, error in enumerate(errors[:-1])
               if error < self.config.visual_cache_oracle_threshold), len(ratios) - 1)
actions, self.model.visual_cache = candidates[chosen]
```

`errors[:-1]` 依次检查 25%、50%、75%，`next` 选第一个误差严格小于阈值的下标；若都不满足，默认下标为最后一项，即 100%。这里不是找误差最小的候选，而是找**满足阈值的最小目标刷新比例**。

随后取出选中候选的动作，并把它对应的视觉缓存提交给下一动作块；其他候选的缓存不再使用。目标比例和实际比例可能因年龄强制刷新而不同。

## 7. 保存记录并返回

```python
synchronize()
oracle_ms = (time.perf_counter() - oracle_start) * 1000
self.model.visual_oracle = {
    "first_chunk": False, "ratio": ratios[chosen], "errors": errors,
    "candidate_ms": candidate_ms, "noise_ms": noise_ms, "oracle_ms": oracle_ms,
}
return actions
```

| 字段 | 含义 |
| --- | --- |
| `first_chunk` | 这里固定为 `False`；首块由外层处理 |
| `ratio` | 选中的目标刷新比例 |
| `errors` | 四个比例对应的动作 MSE |
| `candidate_ms` | 四个候选各自的推理耗时 |
| `noise_ms` | 噪声及前置准备的耗时 |
| `oracle_ms` | 整个视觉理想分配流程的耗时，包含多候选、复制和比较 |

返回选中候选的完整动作块，外层随后截取有效动作维度。`oracle_ms` 是实验实际运行多候选的耗时，不等于未来只执行单个候选的在线耗时。
