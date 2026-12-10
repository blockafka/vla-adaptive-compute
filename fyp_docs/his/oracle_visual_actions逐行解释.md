# `oracle_visual_actions()` 逐行解释

对应代码：`src/lerobot/policies/pi05/modeling_pi05.py` 中的 `PI05Policy.oracle_visual_actions()`。

这个函数在同一个观测下，分别尝试刷新 25%、50%、75%、100% 的有效视觉 token，并比较它们生成的动作。它选择动作误差低于阈值的**最小刷新比例**，返回对应动作，并保存该分支更新后的缓存。

首次动作块没有历史缓存，会先完整计算、建立缓存，不调用这个函数。从后续动作块开始，启用理想分配器时才调用。

## 函数输入

```python
def oracle_visual_actions(self, images, img_masks, tokens, masks, noise, action_dim, model_inputs):
```

这些参数来自 `predict_action_chunk()`：

- `images`：当前观测预处理后的图像。
- `img_masks`：各图像是否有效的掩码。
- `tokens`：当前语言输入的 token 编号。
- `masks`：语言 token 的有效位置掩码。
- `noise`：动作去噪的初始噪声；可以由调用方传入，也可以是 `None`。
- `action_dim`：实际动作维度，用于排除模型输出中填充的维度。
- `model_inputs`：其他模型输入，例如状态、状态掩码以及调用方传入的其他参数。

```python
"""Evaluate all refresh ratios from the same cache and commit only the chosen branch."""
```

函数说明：从相同的历史缓存出发评估各个刷新比例，最后只保留选中分支的缓存。

## 准备候选比例、缓存和噪声

```python
ratios = (0.25, 0.5, 0.75, 1.0)
```

定义四个候选目标刷新比例，按从小到大排列。比例针对**有效视觉 token 的数量**；目标刷新数量在 `sample_actions()` 中向上取整。例如有效 token 为 512 个时，四个目标数量分别为 128、256、384、512。达到最大年龄的位置必须刷新，因此实际数量可能超过目标数量。

```python
previous_cache = self.model.visual_cache
```

保存当前动作块开始之前的历史缓存引用。下面每个候选分支都会从它复制一份缓存，保证各分支从相同历史状态开始。

```python
if noise is None:
```

如果调用方没有提供初始噪声，就在这里生成一次。若调用方已经提供，则直接使用传入的噪声。

```python
shape = (tokens.shape[0], self.config.chunk_size, self.config.max_action_dim)
```

确定噪声形状：`[batch size, 模型生成的动作步数, 模型的最大动作维度]`。例如当前配置生成 50 步动作，实际维度与模型最大动作维度分别由配置和模型决定。

```python
noise = self.model.sample_noise(shape, tokens.device)
```

在语言 token 所在的设备上生成噪声。四个候选分支都使用这**同一份初始噪声**，避免因为初始噪声不同而影响动作误差比较。

```python
candidates = []
```

准备一个列表，依次保存四个候选分支的动作和运行后的缓存。

## 分别运行四个候选分支

```python
try:
```

开始保护下面的候选计算；无论循环正常结束还是中途出错，后面的 `finally` 都会先恢复历史缓存引用。

```python
for ratio in ratios:
```

依次尝试 `0.25`、`0.5`、`0.75`、`1.0`。这是顺序执行四次模型计算，不是一次计算同时得到四个结果。

```python
self.model.visual_cache = deepcopy(previous_cache)
```

深拷贝一份动作块开始前的历史缓存，交给当前分支。因为部分刷新会修改缓存，这样才能避免上一个候选分支的修改影响下一个候选分支。

```python
actions = self.model.sample_actions(
    images, img_masks, tokens, masks, noise=noise, visual_refresh_ratio=ratio, **model_inputs
)
```

对当前观测运行一次动作生成：

1. 图像、语言和其他输入与其他候选分支相同。
2. `noise=noise`：使用同一份初始噪声。
3. `visual_refresh_ratio=ratio`：指定当前分支的目标刷新比例；先选达到最大年龄的位置，其余名额按排名选取。
4. `**model_inputs`：把字典中的其他输入展开为关键字参数。

返回的 `actions` 是当前分支生成的动作块；与此同时，`sample_actions()` 会更新当前分支的视觉缓存。

```python
candidates.append((actions, self.model.visual_cache))
```

将当前分支的动作和更新后的缓存作为一对保存。例如四个分支跑完后，列表顺序与 `ratios` 相同。保存缓存是因为最终选定分支后，下一动作块必须沿用这个分支产生的历史状态。

```python
finally:
    self.model.visual_cache = previous_cache
```

四个分支跑完后先恢复原来的历史缓存引用。如果计算中途报错，也会先恢复，再将异常继续抛出；此时不会提交某个尚未选定的候选缓存。

## 计算各分支的动作误差

```python
reference = candidates[-1][0][:, :self.config.n_action_steps, :action_dim].float()
```

取 100% 刷新分支的动作用作参考：

- `candidates[-1]`：最后一个候选，即 `1.0` 比例。
- `[0]`：取这个候选的动作，而不是缓存。
- `:`：保留所有 batch 样本；当前视觉缓存路径只支持 batch size 1。
- `:self.config.n_action_steps`：只取实际准备执行的前若干步。例如模型生成 50 步、配置执行前 10 步，就只比较前 10 步。
- `:action_dim`：只保留实际动作维度，排除填充维度。
- `.float()`：转换为 `float32` 计算误差。

这里的参考是**从当前同一历史缓存出发、刷新全部有效视觉位置的候选分支**，不是一条从回合开始就始终全刷新的独立轨迹。

```python
errors = [
    (actions[:, :self.config.n_action_steps, :action_dim].float() - reference).square().mean().item()
    for actions, _ in candidates
]
```

对四个候选逐个计算动作均方误差（MSE）：

1. `for actions, _ in candidates`：遍历候选，取动作；`_` 表示这里不使用缓存。
2. `actions[:, :self.config.n_action_steps, :action_dim].float()`：和参考动作一样，只取执行步数及实际动作维度，并转为 `float32`。
3. `- reference`：对应元素相减。
4. `.square()`：每个差值平方。
5. `.mean()`：对选出的所有动作元素求平均，得到一个误差。
6. `.item()`：转为普通 Python 数值。

最终 `errors` 有四个值，顺序对应 25%、50%、75%、100%。这是模型输出动作空间中的误差，发生在动作后处理之前；100% 分支与自身比较，因此在数值正常时误差为 0。

例如实际运行中的一组误差约为：

```text
刷新比例：  25%       50%       75%       100%
动作 MSE：  0.000516  0.000150  0.000058  0
```

```python
if not all(math.isfinite(error) for error in errors):
    raise ValueError("Non-finite action error in visual cache oracle")
```

检查四个误差是否都是有限数值。如果出现 `NaN` 或正负无穷，就报错，避免拿异常数值选择刷新比例。

## 选择并提交一个分支

```python
chosen = next((i for i, error in enumerate(errors[:-1])
               if error < self.config.visual_cache_oracle_threshold), len(ratios) - 1)
```

这句可以拆成下面几个意思：

1. `errors[:-1]`：只检查前 3 个误差，即 25%、50%、75%；100% 是兜底选项。
2. `enumerate(...)`：同时取得下标 `i` 和对应误差。
3. `error < ...threshold`：检查误差是否**严格小于**设定阈值；等于阈值不算通过。
4. `next(..., len(ratios) - 1)`：按比例从小到大，找到第一个通过的下标；如果都不通过，就使用最后一个下标，即 100%。

例如误差为 `[0.03, 0.008, 0.002, 0]`、阈值为 `0.01`，25% 不通过，50% 首先通过，因此选择 50%，不需要假定误差一定随比例单调变化。阈值为 0 时，前三个分支的非负 MSE 都不可能严格小于它，因此总是选择 100%。

```python
actions, self.model.visual_cache = candidates[chosen]
```

取出选中分支保存的动作和缓存：动作作为本次输出，缓存成为下一动作块的历史缓存。其他分支的缓存不被提交。

```python
self.model.visual_oracle = {"first_chunk": False, "ratio": ratios[chosen], "errors": errors}
```

记录理想分配器的信息：

- `first_chunk: False`：这不是建立缓存的首个动作块。
- `ratio`：最终选择的目标刷新比例；实际比例可能因强制刷新更大。
- `errors`：四个候选比例对应的动作误差。

```python
return actions
```

返回选中分支生成的动作块。调用方随后会按实际动作维度裁剪；执行时使用配置的动作步数。

## 如何理解实验耗时

这个理想分配器为了知道该选哪个比例，会实际运行四次候选推理。因此它本身的总耗时包含四个分支，**不能直接当成只运行所选比例时的耗时**。如果要评估理想选择带来的潜在加速，还需要单独测量所选分支的执行耗时，并明确计时口径。
