# QuestionGenerate

生成中文数学题，用独立的符号计算核对标准答案，并评审模型解答和分步推导。八个参数化题族覆盖代数几何、复分析与复几何。生成、审计和本地判分可离线运行，教师评审需要兼容 OpenAI Chat Completions 的接口。

[4 道样题](examples/problems.jsonl) · [4 条 Step-5 rollout](examples/step_rollouts.jsonl) · [字段说明与样例索引](examples/README.md) · [历史评测](benchmarks/math-v1.md)

## 安装

使用 Python 3.10 或更高版本，在仓库根目录执行以下命令。依赖版本见 [requirements.txt](requirements.txt)。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m questiongenerate --help
```

安装后也可以使用 `questiongenerate` 命令。Windows PowerShell 下用 `.venv\Scripts\Activate.ps1` 激活环境。

## 离线生成与审计

先检查随仓库提供的四道题，再用合成的 RouterData 格式记录生成 64 道题。每次生成都需要新的输出目录，审计报告也需要新的文件名。

```sh
python -m questiongenerate audit --problems examples/problems.jsonl
python -m questiongenerate generate \
  --source examples/fixtures/candidates.jsonl \
  --seeds questiongenerate/math/demo_seeds.json \
  --output runs/demo --per-family 8 --seed 42
python -m questiongenerate audit \
  --problems runs/demo/problems.jsonl --report runs/demo/audit.json
```

生成器按题族和随机种子抽取参数，用公式生成题面、答案和参考推导。每个题族可生成 1 到 64 题。相同题族或同一来源会话只进入一个切分。

| 输出文件 | 用途 |
|---|---|
| `prompts.jsonl` | 仅含题目 ID、题族、切分和模型可见的消息。训练时选取 `split=train` |
| `problems.jsonl` | 另含标准答案、判分约定、参考解、生成参数与来源标识 |
| `audit.json` | 独立求解、判分正反例、重复项、切分与来源检查结果 |

使用自己的数据时，将 `--source` 指向每行含 `event_id`、`session_id`、`domains` 的 JSONL 文件。按 [种子映射](questiongenerate/math/demo_seeds.json) 为八个题族各指定一个带 `math` 标签的事件。通过 `--seeds` 选择映射。省略时优先读取源码目录下的本地 `questiongenerate/math/router_seeds.json`，缺省使用合成映射。生成器仅读取来源标签和标识，题面由 [题族函数](questiongenerate/math/families.py) 构造。

## 检查解答与轨迹

下面的示例离线核对四组数据。判分器要求最后一行只有一个 `FINAL:` 标记和指定顺序的 JSON 整数数组。轨迹解析器检查步骤顺序、引用与假设作用域。两项检查都无法证明每一步推导正确。

```python
from pathlib import Path

from questiongenerate.evaluate.trace import parse_trace
from questiongenerate.math.verify import grade
from questiongenerate.utils.jsonl import read_jsonl

examples = Path("examples")
problems = {p["problem_id"]: p for p in read_jsonl(examples / "problems.jsonl")}
for row in read_jsonl(examples / "step_rollouts.jsonl"):
    trace = parse_trace(row)
    problem = problems[row["problem_id"]]
    print(trace.trace_id, len(trace.steps), grade(problem, row["answer"]))
```

## 教师评审

将 [.env.example](.env.example) 复制为 `.env`，填写 `QG_PRIMARY_BASE_URL`、`QG_PRIMARY_API_KEY` 和 `QG_PRIMARY_MODEL`。API 根地址通常以 `/v1` 结尾。源码运行默认读取仓库根目录的配置，普通安装后默认读取工作目录。可用 `--env-file` 指定路径，进程环境变量优先。

下面两条命令会调用配置的模型。第一条提交题面与候选解答，第二条按步骤、依赖和结论提交结构化评审材料。

```sh
python -m questiongenerate evaluate \
  --problems examples/problems.jsonl --answers examples/step_rollouts.jsonl \
  --teacher PRIMARY --output runs/answer-reviews.jsonl
python -m questiongenerate evaluate-trace \
  --traces examples/step_rollouts.jsonl \
  --teacher PRIMARY --output runs/trace-reviews.jsonl
```

### 答案评审

题目记录至少需要 `problem_id` 和 `messages` 或 `prompt`。候选记录需要相同的 `problem_id` 和解答文本 `answer`，可选 `answer_id`。完整题库会额外触发本地判分。

重复指定 `--teacher` 可让多位教师独立给出题目有效性、答案正确性、0–4 分与证据。也可在 `QG_EVALUATE_TEACHERS` 中用逗号分隔默认教师。判决一致时取下中位数。可用 `--arbiter ARBITER` 或 `QG_EVALUATE_ARBITER` 指定另一位教师复核争议或不确定结果。请求或响应格式错误会记入报告，命令以非零状态退出。

### 轨迹评审

| 层次 | 评审内容 |
|---|---|
| `steps` | 在相关假设和直接依赖成立时，当前推导能否支持声明 |
| `transitions` | 前后步骤的定义域、量词、前提和分支是否衔接 |
| `global` | 结论及其依赖是否覆盖原题目标和所有必要情形 |

每层报告判决、证据和 0–3 分。`needs_context` 的分数为空。局部上下文不足时最多向上游扩展一次，超过 `--max-context-chars` 预算则标记待复核。报告分别汇总结论依赖链和整条轨迹，并标出首个检出的主线错误。

## 代码与测试

| 目录 | 职责 |
|---|---|
| [questiongenerate/math](questiongenerate/math) | 题族、生成器、确定性判分、独立求解与审计 |
| [questiongenerate/evaluate](questiongenerate/evaluate) | 教师评分、争议裁决、轨迹解析与分层评审 |
| [questiongenerate/utils](questiongenerate/utils) | 配置加载、API 客户端、JSONL 读写 |
| [tests](tests) | 离线回归测试，接口测试使用本地模拟服务 |

```sh
python -m unittest discover -s tests -v
```

本地凭据、原始映射和 `runs/` 下的实验输出由 Git 忽略。公开示例使用合成来源标识。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
