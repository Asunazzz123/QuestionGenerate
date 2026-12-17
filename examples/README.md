# 题目与 Step-5 rollout

两份文件均为 UTF-8 JSONL，每行一条记录，按 `problem_id` 一一对应。四条记录选自一次 64 题的 Step-5 运行，均通过最终答案判分。样例用于展示格式，不能据此估算模型准确率。

| 行 | 题目 | 切分 | 最终答案 | 标注步骤 |
|---|---|---|---|---:|
| 1 | 特征 5 下纤维积的分支与重数 | train | `[3, 5]` | 4 |
| 2 | 无穷小基变换后的环与切空间 | holdout | `[4, 1]` | 4 |
| 3 | 距离平方的 Wirtinger 导数 | train | `[-2, 1]` | 3 |
| 4 | 共形度量在原点的 Gauss 曲率 | holdout | `[12]` | 3 |

## [problems.jsonl](problems.jsonl)

`messages[0].content` 是题面。模型作答只需要 `messages`。其余字段供本地使用，包含题族、生成参数、答案格式 `answer_spec`、标准答案数组 `answer` 和参考推导 `reference_solution`。来源中的事件与会话 ID 已替换为 [合成记录](fixtures/candidates.jsonl) 的标识。

## [step_rollouts.jsonl](step_rollouts.jsonl)

- `model` 是接口返回的模型名称。实际输入为原题 `problem` 加上第二条用户消息 `additional_instruction`。
- `reasoning_content` 保存 API 返回的推理文本，`answer` 保存原始解答正文和末行答案。接口另一个同值字段 `reasoning` 已去重。
- `annotation_source=post_hoc_from_answer` 表示根据解答正文事后整理了 `steps` 和 `conclusions`。步骤边界及依赖由整理者标注，模型原文保存在上述两个文本字段。
- 每步用 `id` 标识，`claim` 给出结论，`reasoning` 给出该步依据，`depends_on` 只引用前面的步骤。`conclusions` 列出最终结论的步骤 ID。含局部假设的轨迹还可用 `assumptions`、`scope` 和 `discharges` 描述假设的引入与解除。

例如第二题中，第一步把坐标环化为 Q[e]/(e⁴)。第二步和第三步分别据此计算环维数和切空间维数，第四步合并两个结果。两条分支共享第一步，彼此独立。

用下列命令查看第二题的依赖关系。完整的离线校验与在线评审命令见[项目说明](../README.md#检查解答与轨迹)。

```sh
jq -s '.[1] | {problem, steps, conclusions}' examples/step_rollouts.jsonl
```
