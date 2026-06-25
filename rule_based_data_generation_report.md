# 基于规则构造 Rerank 数据集报告

## 1. 目标

当前项目的规则构造脚本用于把已经抽取好的商品结构化可比属性，转换成 Qwen3 Rerank 训练所需的 pointwise 样本。

核心目标是让 rerank 模型学习：

1. 用户 query 中的数值、单位、对象、条件是否和商品文档真实匹配；
2. 只看到了相似属性不等于真正满足约束；
3. 对边界数值、单位换算、对象错配、条件错配、多条件部分满足等 hard negative 有区分能力。

当前规则构造脚本：

```text
data_gen_script/generate_doc_centric_rerank_data.py
```

当前生成结果统计文件：

```text
data/rerank_pointwise/stats.json
```

## 2. 输入数据

规则构造不是直接从原始 markdown 文档里抽属性，而是基于前一步 LLM 已经抽取出的结构化属性结果进行构造。

主要输入包括两类文件：

```text
data/attribute/test_structured_facts.jsonl
data/processed_markdown_content.jsonl
```

其中 `test_structured_facts.jsonl` 每条数据里主要使用：

```json
{
  "doc_id": 123,
  "title": "商品标题",
  "comparable_numeric_facts": [
    {
      "raw_attribute": "包装重量",
      "normalized_attribute": "重量",
      "object": "包装",
      "value_type": "number",
      "value": 1.2,
      "unit": "kg",
      "normalized_value": 1200,
      "normalized_unit": "g",
      "condition": {},
      "evidence": "包装重量：1.2kg"
    }
  ]
}
```

其中最关键的字段是：

```text
raw_attribute            原始属性名
normalized_attribute     归一化属性名
object                   属性所属对象，例如包装、耳机、充电盒、机身
value_type               number / range / date
value                    原始单值
min_value / max_value    原始范围值
normalized_value         归一化后的单值
normalized_min_value     归一化后的范围下界
normalized_max_value     归一化后的范围上界
normalized_unit          归一化单位
condition                条件，例如降噪状态、使用方式、纸张类型、覆盖率
evidence                 支持该属性的原文片段
```

`processed_markdown_content.jsonl` 主要用于按 `doc_id` 找回完整的商品 chunk 文本，最终写入训练样本的 `doc_text` 字段。

## 3. 总体构造方式

当前采用的是 doc-centric 构造方式，也就是围绕一个商品文档自身生成正负样本。

流程如下：

```text
读取结构化属性
  -> 按 doc_id 找回商品 markdown 文档
  -> 清洗无效属性和过泛属性
  -> 把每个 fact 转成可验证的 constraint
  -> 基于 constraint 生成 positive query
  -> 基于同一 fact 反向生成 hard negative query
  -> 组合多个 fact 生成多条件 positive 和 partial-match negative
  -> 用规则校验当前 doc 是否满足 query 约束
  -> 写出 train/test JSONL
```

这种方式的特点是：每个样本中的 `query` 和 `doc_text` 都来自同一个商品文档，但 negative query 是通过改变边界、单位、对象或条件构造出来的，因此当前文档不满足该 query。

## 4. 数据过滤策略

规则构造前会做较多过滤，主要是为了降低脏标签。

### 4.1 跳过没有 doc_id 的数据

没有 `doc_id` 的结构化属性无法和原始文档对应，直接跳过。

### 4.2 跳过属性列表为空的数据

如果 `comparable_numeric_facts` 不存在、不是列表或为空，说明当前文档没有可用于构造数值约束的属性，直接跳过。

### 4.3 跳过找不到原始文档的数据

如果结构化属性里有 `doc_id`，但在 markdown 文档文件里找不到对应 `doc_text`，会跳过。

### 4.4 跳过无效 fact

单个 fact 会被校验：

1. `value_type` 必须是 `number`、`range` 或 `date`；
2. `normalized_attribute` 不能为空；
3. 非日期类型必须有单位；
4. 数值或范围值必须能转成可比较形式；
5. 条件字段 `condition` 如果不是对象，会被当成空条件。

### 4.5 过滤 object 为“商品”的 fact

如果 fact 的 `object` 是“商品”，当前脚本直接不用这个 fact。

原因是这类属性过于泛化，例如：

```text
有没有商品重量不超过1kg的耳机？
有没有商品电池容量不少于500mAh的耳机？
```

这种 query 语义不够具体，容易让模型学到模糊匹配。相比之下：

```text
有没有包装重量不超过1kg的耳机？
有没有充电盒电池容量不少于500mAh的耳机？
```

更适合作为训练数据。

### 4.6 过滤无法识别品类的文档

脚本会从标题和文档开头推断品类，例如耳机、硒鼓、墨盒、打印机、平板电脑、笔记本电脑等。

如果推断结果只能落到泛化的“商品”，会跳过该文档，因为最终 query 中出现：

```text
有没有满足xxx的商品？
```

这类表达太泛，不适合训练。

## 5. 约束抽象

脚本会把每个结构化 fact 转成一个统一的 `Constraint`。

一个约束包含：

```text
raw_attribute
normalized_attribute
object
operator
value / min_value / max_value
unit
condition
value_type
```

例如一个事实：

```json
{
  "raw_attribute": "包装重量",
  "normalized_attribute": "重量",
  "object": "包装",
  "normalized_value": 1200,
  "normalized_unit": "g"
}
```

可以转成 positive 约束：

```json
{
  "normalized_attribute": "重量",
  "object": "包装",
  "operator": "<=",
  "value": 1200,
  "unit": "g",
  "value_type": "number"
}
```

也可以转成边界 negative 约束：

```json
{
  "normalized_attribute": "重量",
  "object": "包装",
  "operator": "<",
  "value": 1200,
  "unit": "g",
  "value_type": "number"
}
```

当前文档如果刚好是 `包装重量 = 1200g`，则满足 `<= 1200g`，但不满足 `< 1200g`。

## 6. 属性方向规则

不同属性的比较方向不同。脚本按属性类别选择 positive 和 negative 的操作符。

### 6.1 越大越好的属性

这类属性通常用“至少、不少于、不低于”等表达构造 positive。

包括：

```text
打印页数
续航时间
电池容量
蓝牙版本
质保期限
保质期
积分
内存容量
硬盘存储
屏幕刷新率
分辨率
```

示例：

```text
事实：耳机续航时间 = 8小时
positive：有没有耳机续航不少于8小时的耳机？
boundary negative：有没有耳机续航超过8小时的耳机？
```

### 6.2 越小越好的属性

这类属性通常用“不超过、不高于、低于”等表达构造 positive。

包括：

```text
重量
碳粉重量
长度
宽度
高度
厚度
直径
深度
蓝牙游戏时延
时延
```

示例：

```text
事实：包装重量 = 500g
positive：有没有包装重量不超过500g的耳机？
boundary negative：有没有包装重量低于500g的耳机？
```

### 6.3 范围属性

范围属性使用 `covers` 语义，即文档中的范围需要覆盖 query 中的范围。

包括：

```text
工作温度范围
存放温度范围
工作湿度范围
存放湿度范围
```

示例：

```text
事实：工作温度范围 = -10°C 到 45°C
positive：有没有工作温度范围覆盖-10°C到45°C的设备？
```

### 6.4 日期属性

日期属性按日期先后比较。

包括：

```text
上市日期
生产日期
使用终止日期
```

示例：

```text
事实：上市日期 = 2024-05-01
positive：有没有上市日期不早于2024-05-01的商品？
boundary negative：有没有上市日期晚于2024-05-01的商品？
```

实际构造时如果品类是泛化的“商品”，该文档仍会被过滤，不会写入最终样本。

## 7. 单位换算

脚本在约束校验时支持部分常见单位换算，避免因为单位表达不同造成误判。

当前支持：

```text
重量：g / kg / 克 / 千克
长度：mm / cm / m / 毫米 / 厘米 / 米
时间：分钟 / 小时 / 天
```

例如：

```text
事实：包装重量 = 1000g
query：包装重量大于1kg
```

规则校验时会把单位换算到同一尺度后再比较。

这也用于生成 `unit_boundary_negative`，例如文档是 `1000g`，可以构造：

```text
有没有包装重量低于1kg的耳机？
```

如果当前文档刚好是 `1000g`，则它不满足 `低于1kg`，因此 label 为 0。

## 8. Query 表达方式

脚本把一个或多个 constraint 渲染成自然语言 query。

基础模板包括：

```text
有没有{约束描述}的{品类}？
想找{约束描述}的{品类}。
有没有满足{约束描述}的{品类}？
```

单条件示例：

```text
有没有包装重量不超过500g的耳机？
想找充电盒电池容量不少于500mAh的耳机。
有没有满足蓝牙版本为5.3的耳机？
```

多条件示例：

```text
有没有包装重量不超过500g、耳机续航不少于8小时的耳机？
想找充电盒电池容量不少于500mAh、蓝牙版本为5.3的耳机。
```

### 8.1 “其他可比数值属性”的处理

如果 `normalized_attribute` 被 LLM 标成了：

```text
其他可比数值属性
```

脚本不会把这个归一化名称直接写进 query，而是回退使用 `raw_attribute`。

原因是：

```text
有没有其他可比数值属性不小于xxx的耳机？
```

这种 query 不符合用户真实表达。使用原始属性名会更自然。

### 8.2 object 为“商品”的处理

当前最终数据集中不使用 object 为“商品”的属性，也会过滤 query 中包含“商品”的候选样本。

这样做是为了避免生成：

```text
有没有商品重量不超过xxx的耳机？
有没有满足xxx的商品？
```

这类泛化、价值较低的样本。

## 9. Positive 样本构造

positive 样本的定义是：当前文档满足 query 中的全部约束。

输出中：

```text
label = 1
sample_type = positive
negative_type = null
```

### 9.1 单属性 positive

对每个有效 fact 构造一个或多个可满足的 query。

示例 1：

```text
事实：包装重量 = 500g
query：有没有包装重量不超过500g的耳机？
label：1
```

示例 2：

```text
事实：充电盒电池容量 = 500mAh
query：有没有充电盒电池容量不少于500mAh的耳机？
label：1
```

示例 3：

```text
事实：蓝牙版本 = 5.3
query：有没有蓝牙版本为5.3的耳机？
label：1
```

### 9.2 范围属性 positive

如果 fact 是范围值，会生成覆盖关系的 query。

示例：

```text
事实：工作温度范围 = -10°C 到 45°C
query：有没有工作温度范围覆盖-10°C到45°C的设备？
label：1
```

### 9.3 多属性 positive

如果一个文档有多个有效 fact，脚本会组合 2 个或 3 个约束构造多条件 positive。

示例：

```text
事实1：包装重量 = 500g
事实2：蓝牙版本 = 5.3
query：有没有包装重量不超过500g、蓝牙版本为5.3的耳机？
label：1
```

多属性 positive 能训练模型判断“同时满足多个条件”，而不是只匹配其中一个关键词。

## 10. Negative 样本构造

negative 样本的定义是：当前文档不满足 query 中的全部约束。

输出中：

```text
label = 0
sample_type = hard_negative
negative_type = 具体负样本类型
```

当前主要构造 5 类 negative。

## 10.1 boundary_negative

边界负样本通过把 positive 的边界改成当前文档刚好不满足的严格条件。

示例 1，越小越好的属性：

```text
事实：包装重量 = 500g
positive：有没有包装重量不超过500g的耳机？
negative：有没有包装重量低于500g的耳机？
```

当前文档是 `500g`，满足 `不超过500g`，但不满足 `低于500g`。

示例 2，越大越好的属性：

```text
事实：续航时间 = 8小时
positive：有没有耳机续航不少于8小时的耳机？
negative：有没有耳机续航超过8小时的耳机？
```

当前文档是 `8小时`，满足 `不少于8小时`，但不满足 `超过8小时`。

这类负样本主要训练模型对比较符号和边界值敏感。

## 10.2 unit_boundary_negative

单位边界负样本会先把数值换成另一个等价单位，再使用严格比较符构造当前文档不满足的 query。

示例：

```text
事实：包装重量 = 1000g
换算：1000g = 1kg
negative：有没有包装重量低于1kg的耳机？
label：0
```

再如：

```text
事实：续航时间 = 24小时
换算：24小时 = 1天
negative：有没有续航超过1天的耳机？
label：0
```

这类负样本主要训练模型处理单位换算，而不是简单按字符串匹配。

## 10.3 object_mismatch_negative

对象错配负样本会保持属性和值相近，但替换属性所属对象。

示例：

```text
事实：包装重量 = 500g
negative：有没有耳机重量不超过500g的耳机？
label：0
```

这里文档只说明了“包装重量”，没有说明“耳机重量”。即使属性和值很像，也不能判为满足。

再如：

```text
事实：充电盒电池容量 = 500mAh
negative：有没有单耳机电池容量不少于500mAh的耳机？
label：0
```

这类负样本主要训练模型区分：

```text
包装 vs 机身
耳机 vs 充电盒
单耳机 vs 配合充电盒
```

## 10.4 condition_mismatch_negative

条件错配负样本会保持属性、对象、数值相近，但替换条件字段。

示例：

```text
事实：降噪开，续航时间 = 6小时
negative：有没有降噪关时续航不少于6小时的耳机？
label：0
```

再如：

```text
事实：使用方式=配合充电盒，续航时间 = 24小时
negative：有没有单次充电续航不少于24小时的耳机？
label：0
```

这类负样本主要训练模型识别附加条件，而不是只看属性和值。

当前脚本支持的条件替换包括：

```text
降噪：开 / 关
使用场景：聆听音乐 / 语音通话
使用方式：单次充电 / 配合充电盒
模式：声音质量优先 / 连接稳定优先
```

## 10.5 partial_match_negative

部分匹配负样本是多条件 hard negative。

构造方式是：

1. 选择一个当前文档满足的 positive constraint；
2. 再加入一个当前文档不满足的 boundary negative constraint；
3. 组成一个多条件 query；
4. 因为 query 要求全部条件同时满足，所以整体 label 为 0。

示例：

```text
事实1：包装重量 = 500g
事实2：续航时间 = 8小时

query：有没有包装重量不超过500g、续航超过8小时的耳机？
label：0
```

当前文档满足：

```text
包装重量不超过500g
```

但不满足：

```text
续航超过8小时
```

因此整体是 negative。

这类样本非常重要，因为它能训练模型避免“只要命中一个条件就给高分”的错误。

## 11. 标签校验

候选样本生成后不会直接写出，而是会通过规则函数重新判断当前文档是否满足约束。

校验逻辑包括：

1. `normalized_attribute` 必须一致；
2. `object` 必须一致；
3. `condition` 必须完全匹配；
4. 单值属性按比较符判断；
5. 范围属性按覆盖关系判断；
6. 日期属性按日期顺序判断；
7. 支持单位换算后再比较。

只有满足以下条件才会写入：

```text
positive: doc_satisfies(doc, constraints) == True
negative: doc_satisfies(doc, constraints) == False
```

这一步是防止构造逻辑错误导致标签反了。

## 12. 去重和采样

### 12.1 去重

候选样本会按以下信息去重：

```text
query
label
constraints
```

这样可以避免同一文档产生重复 query。

### 12.2 单文档采样数量

当前默认每个文档最多采样：

```text
min_samples_per_doc = 3
max_samples_per_doc = 10
```

如果一个文档能生成很多候选样本，也不会全部写出，避免少数属性很多的文档过度主导训练集。

### 12.3 正负比例

单个文档内优先按近似比例选择：

```text
positive: 约 40%
negative: 约 60%
```

如果某类样本不够，会用另一类候选样本补齐。

## 13. Train/Test 切分

脚本按 `doc_id` 级别切分 train/test，而不是按样本随机切分。

这样可以避免同一个商品文档同时出现在训练集和测试集，降低数据泄漏。

当前默认参数：

```text
test_ratio = 0.05
seed = 20260616
```

## 14. 输出格式

最终每条 JSONL 样本大致如下：

```json
{
  "query_id": "q_00000001",
  "query": "有没有包装重量不超过500g的耳机？",
  "doc_id": 123,
  "doc_text": "# 商品markdown chunk",
  "label": 1,
  "label_text": "yes",
  "sample_type": "positive",
  "negative_type": null,
  "constraints": [
    {
      "raw_attribute": "包装重量",
      "normalized_attribute": "重量",
      "object": "包装",
      "operator": "<=",
      "value": 500,
      "unit": "g",
      "condition": {},
      "value_type": "number"
    }
  ],
  "source_doc_id": 123,
  "source": "doc_centric_rule",
  "reason": "当前文档满足全部约束",
  "title": "商品标题",
  "category": "耳机"
}
```

其中最关键的训练字段是：

```text
query
doc_text
label
```

辅助分析字段是：

```text
sample_type
negative_type
constraints
reason
category
```

这些字段后续可用于分类评估、错误分析、数据清洗和可视化统计。

## 15. 当前数据构造统计

根据当前 `data/rerank_pointwise/stats.json`，本次规则构造统计如下：

```text
输入结构化属性行数：23438
属性列表为空的行数：3119
无有效 fact 的行数：3152
object 为“商品”而被跳过的 fact 数：18003
品类只能识别为“商品”而跳过的行数：768
有效文档数：16399
训练文档数：15579
测试文档数：820
总样本数：148056
训练样本数：140460
测试样本数：7596
```

标签分布：

```text
train positive：60632
train negative：79828
test positive：3292
test negative：4304
```

负样本类型分布：

```text
boundary_negative：27380
unit_boundary_negative：5338
object_mismatch_negative：23490
condition_mismatch_negative：37
partial_match_negative：27887
```

可以看到 `condition_mismatch_negative` 数量明显偏少，原因是只有包含可替换条件的属性才能构造这种负样本。后续如果想增强条件理解能力，可以在属性抽取阶段更系统地抽取 `condition`，或者扩展条件替换词表。

## 16. 构造时重点考虑的问题

### 16.1 避免泛化 query

过泛的 object 或 category 会让 query 变得不自然，因此当前过滤：

```text
object = 商品
category = 商品
query 中包含 商品
```

### 16.2 避免把“其他可比数值属性”写进 query

`normalized_attribute = 其他可比数值属性` 只是兜底分类，不适合面向用户，因此 query 中使用 `raw_attribute`。

### 16.3 避免只做简单随机负样本

如果 negative 只是随机换一个文档，很容易过简单。当前负样本大多来自同一文档的属性扰动，更接近 hard negative：

```text
数值边界很接近
单位等价但比较符不满足
属性对象相似但不同
条件相似但不同
多条件中部分满足
```

### 16.4 保留 constraints 方便追溯

每条样本都保留结构化 constraints，后续可以：

1. 检查标签是否合理；
2. 统计不同属性的样本分布；
3. 按 negative_type 做分类评估；
4. 定位模型错误到底是数值、单位、对象还是条件问题。

### 16.5 按 doc_id 切分避免泄漏

同一商品文档生成的样本高度相关。如果按样本级随机切分，测试集里可能出现训练集中见过的同一商品文档，评估结果会偏高。因此当前按文档切分。

## 17. 当前规则方法的局限

当前规则方法适合快速构造可控的数值比较训练数据，但仍有局限：

1. 依赖前一步 LLM 属性抽取质量，如果属性抽错，后续规则标签也会受影响；
2. 属性方向规则是人工维护的，未覆盖的属性可能使用默认方向；
3. 条件错配样本较少，说明 `condition` 抽取和规则枚举还有增强空间；
4. object 过滤较严格，会丢弃一部分原本可能可用的数据；
5. query 模板相对有限，语言多样性不如 LLM 改写；
6. 当前是 doc-centric 构造，没有做全库范围的跨文档检索级 negative 挖掘。

## 18. 后续可改进方向

可以优先考虑以下改进：

1. 扩充属性统计脚本，根据全量 `normalized_attribute` 和 `object` 分布动态维护规则表；
2. 增加更多属性方向规则，尤其是价格、功率、容量、速度、噪声、分辨率等；
3. 增强 `condition` 抽取，让条件错配负样本更丰富；
4. 增加 query 模板或引入 LLM 改写，但改写后仍保留 constraints 校验；
5. 引入跨文档 hard negative，从同品类其他商品中找数值接近但不满足的文档；
6. 训练和测试时按 `negative_type`、`attribute`、`category` 分组评估，定位模型薄弱点。

