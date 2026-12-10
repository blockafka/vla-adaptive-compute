# `oracle_joint_actions` 模块拆解

源码：`src/lerobot/policies/pi05/modeling_pi05.py` 中的 `PI05Policy.oracle_joint_actions`。

## 这个函数做什么

对当前观测，先选视觉 token 的刷新比例，再选动作迭代步数。两个选择都用动作 MSE 判断：依次尝试候选，选择误差**严格小于**对应阈值的最小候选；都不满足则选最后一个候选。

流程：生成一份噪声 → 比较视觉比例 → 固定选中的视觉前缀 → 比较动作步数 → 提交选中的缓存和动作。

这是实验用的理想分配器，需要实际运行多个候选；后续训练的分配网络预计只选择一个配置。

## 1. 输入和设备

```python
device = tokens.device
```

- `images`、`img_masks`：预处理后的图像和相机有效性掩码。
- `tokens`、`masks`：任务文本 token 和有效性掩码。
- `noise`：动作去噪的初始噪声；为 `None` 时在本函数生成。
- `action_dim`：实际有效动作维度，用于误差计算。
- `model_inputs`：其他模型输入，例如机器人状态。
- `device`：根据文本所在设备，确定计时同步和生成噪声所用的设备。

## 2. 定义计时方法

```python
def timed(call):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000
```

`call` 是一个待执行的函数。执行前后同步 GPU，等待异步计算完成，再用 `perf_counter()` 测量时间，单位是毫秒。返回计算结果和耗时。

接着同步并记录 `oracle_start`，用于测量整个理想分配流程，包括候选计算、缓存复制和误差比较。

## 3. 准备共同的初始噪声

```python
if noise is None:
    shape = (tokens.shape[0], self.config.chunk_size, self.config.max_action_dim)
    noise, noise_ms = timed(lambda: self.model.sample_noise(shape, device))
else:
    noise, noise_ms = timed(lambda: noise.to(device=device, dtype=torch.float32))
```

噪声的三个维度依次是批大小、动作块长度、模型内部最大动作维度。若调用方没有提供噪声，就生成一份；否则将其转到指定设备并转为 `float32`。

后续所有视觉和动作候选都使用这同一份初始噪声，避免噪声不同干扰比较。`noise_ms` 是准备噪声的耗时。

## 4. 准备视觉候选和历史缓存

```python
previous_cache = self.model.visual_cache
first_chunk = previous_cache is None
ratios = (1.0,) if first_chunk else (0.25, 0.5, 0.75, 1.0)
candidates = []
```

`previous_cache` 是上一动作块留下的视觉缓存。首块没有历史缓存，因此只计算 100% 全刷新；后续块依次计算四个比例。`candidates` 用来保存各比例的结果。

## 5. 逐个计算视觉候选

```python
try:
    for ratio in ratios:
        self.model.visual_cache = deepcopy(previous_cache)
        prefix, prefix_ms = timed(lambda: self.model.sample_actions(
            images, img_masks, tokens, masks, noise=noise,
            visual_refresh_ratio=ratio, return_prefix=True, **model_inputs,
        ))
        action, action_ms = timed(lambda: self.model.actions_from_prefix(*prefix, noise, 10))
        candidates.append((prefix, action, self.model.visual_cache, prefix_ms, action_ms))
finally:
    self.model.visual_cache = previous_cache
```

每个候选先复制同一份历史缓存，再按当前 `ratio` 计算视觉前缀；`return_prefix=True` 让 `sample_actions` 返回前缀需要的掩码和 KV 缓存，而不是继续生成动作。`actions_from_prefix` 再使用这个前缀和共同噪声，完整运行一次 **10 步**去噪。

每个候选保存五项：前缀、10 步动作、该候选更新后的视觉缓存、前缀耗时、10 步动作耗时。`deepcopy` 防止候选互相修改缓存；`finally` 确保候选计算结束或报错时，先恢复原来的历史缓存。最终提交哪个缓存由后面决定。

## 6. 定义动作误差

```python
actual = action[:, :self.config.n_action_steps, :action_dim].float()
expected = reference[:, :self.config.n_action_steps, :action_dim].float()
error = (actual - expected).square().mean().item()
```

只比较将要执行的前 `n_action_steps` 个动作以及有效的 `action_dim` 个维度；联合实验要求执行前 10 个动作。转为 `float32` 后，逐元素相减、平方、求平均，得到一个 MSE 标量。

`math.isfinite` 检查误差不是 NaN 或无穷大，否则报错，避免异常值参与选择。

## 7. 选择视觉比例

```python
full_reference = candidates[-1][1]
visual_errors = [action_error(candidate[1], full_reference) for candidate in candidates]
visual_index = next(
    (i for i, error in enumerate(visual_errors[:-1])
     if error < self.config.visual_cache_oracle_threshold), len(ratios) - 1
)
```

最后一个候选是 100% 刷新、10 步动作，以它作为视觉比较的参考。四个候选按顺序计算与参考的动作 MSE，`visual_errors` 的顺序与 `ratios` 一致。

从前面的候选中选择第一个误差严格小于视觉阈值的；若都不满足，则回退到最后的 100%。首块只有 100% 候选，直接回退到它。

随后从 `candidates[visual_index]` 取出选中的前缀、10 步参考动作、缓存和耗时。

## 8. 在选中的视觉前缀上选择动作步数

```python
steps = (2, 4, 8, 10)
for count in steps[:-1]:
    action, elapsed = timed(lambda: self.model.actions_from_prefix(*prefix, noise, count))
    actions.append(action)
    action_times.append(elapsed)
actions.append(reference)
action_times.append(reference_ms)
```

固定刚选中的视觉前缀和同一份初始噪声，分别完整运行 2、4、8 步去噪。10 步动作在视觉候选阶段已经算过，直接复用，不重复运行。`actions` 和 `action_times` 都按 `steps` 顺序排列。

接着计算各动作候选相对于**选中视觉比例下的 10 步动作**的 MSE，按 2、4、8 的顺序寻找第一个严格小于动作阈值的候选；没有满足的就选择 10 步。首块虽然只能选择 100% 视觉刷新，仍会执行这一动作步数选择。

## 9. 提交缓存并保存记录

```python
final_error = action_error(actions[action_index], full_reference)
self.model.visual_cache = selected_cache
```

`final_error` 是最终选中动作相对于**100% 视觉刷新、10 步动作**的 MSE，供事后检查；它不参与前面的两阶段选择，因此两个阶段分别满足阈值，并不代表这个最终误差一定小于同一个阈值。

`selected_cache` 才是提交给下一动作块使用的视觉缓存，其他候选的缓存不会提交。同步设备后记录 `oracle_ms`，并将结果写入 `self.model.visual_oracle`：

| 字段 | 含义 |
| --- | --- |
| `first_chunk` | 是否为首块 |
| `ratio`、`visual_ratios` | 选中的目标刷新比例、各候选比例 |
| `errors` | 各视觉候选相对于全刷新 10 步动作的 MSE |
| `action_steps`、`action_errors` | 选中步数、各步数相对于选中视觉前缀下 10 步动作的 MSE |
| `final_error` | 最终动作相对于全刷新 10 步动作的 MSE |
| `prefix_ms`、`visual_action_ms` | 各视觉候选的前缀耗时、对应的 10 步动作耗时 |
| `action_ms` | 选中视觉前缀下，各动作步数的耗时 |
| `noise_ms`、`oracle_ms` | 准备噪声耗时、整个理想分配流程耗时 |
| `selected_prefix_ms`、`selected_action_ms` | 选中前缀和选中动作步数的耗时 |

最后返回 `actions[action_index]`，即选中步数生成的完整动作块。外层随后会截取有效动作维度。目标刷新比例与实际刷新比例可能因年龄强制刷新而不同，实际比例由评测代码另行记录。
