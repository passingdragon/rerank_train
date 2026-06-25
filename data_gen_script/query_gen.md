# 基于 doc-centric 的 Qwen3 Rerank Pointwise 数据构造方案

## 1. 动机

当前商品说明 RAG 数据库已经抽取出了每个商品 chunk 对应的结构化可比数值属性，例如：

* 打印页数
* 包装重量
* 长度 / 宽度 / 高度
* 蓝牙版本
* 续航时间
* 电池容量
* 工作温度范围
* 存放温度范围
* 质保期限
等等等
目标是构造 pointwise rerank 训练数据，用于微调 Qwen3 Rerank，使其在遇到数值比较类 query 时，能够判断某个商品 chunk 是否真正满足 query 的约束。

最终训练数据形式为：

```json
{
  "query": "有没有打印页数不少于5000页的硒鼓？",
  "doc": "商品说明 chunk",
  "label": 1
}
```

其中：

```text
label = 1 表示当前 chunk 满足 query
label = 0 表示当前 chunk 不满足 query
```

当前阶段采用更简单的 doc-centric 构造方式：

```text
一个商品 doc
  ↓
读取该 doc 的结构化数值属性
  ↓
围绕该 doc 生成 positive query 和 negative query
  ↓
当前 doc 与这些 query 组成 pointwise 样本
```

该方式的优点是：

1. 实现简单，适合快速构造第一版训练数据；
2. 不需要对全库做复杂的 constraint matching；
3. 可以直接利用已经抽取好的结构化属性；
4. 标签可以通过规则生成，避免让 LLM 判断正负；
5. 可以较快得到一批数值比较能力增强数据，用于 Qwen3 Rerank 的初步微调。

---

## 2. 简单流程

### 2.1 输入数据

每条商品数据包含：

```json
{
  "doc_id": 20521,
  "title": "扬帆耐立YFHC LX-HC5843红鼓...",
  "doc_text": "# 扬帆耐立YFHC LX-HC5843红鼓...",
  "category": "硒鼓",
  "brand": "扬帆耐立",
  "comparable_numeric_facts": [
    {
      "raw_attribute": "打印页数",
      "normalized_attribute": "打印页数",
      "object": "商品",
      "value_type": "number",
      "normalized_value": 5000,
      "normalized_unit": "页",
      "condition": {
        "纸张": "A4",
        "覆盖率": "5%"
      },
      "evidence": "打印页数：5000页(A4,5%)"
    }
  ]
}
```

其中最重要的字段是：

```text
normalized_attribute
object
value_type
normalized_value
normalized_min_value
normalized_max_value
normalized_unit
condition
evidence
```

---

### 2.2 总体构造流程

```text
Step 1：遍历每个商品 doc
Step 2：读取该 doc 的 comparable_numeric_facts
Step 3：根据每个 fact 生成 positive query
Step 4：根据每个 fact 生成 negative query
Step 5：根据多个 fact 组合生成多条件 query
Step 6：为每个 query 生成 pointwise 样本
Step 7：使用 LLM 改写 query，增强表达多样性
Step 8：校验改写后的 query 是否保持原始约束
Step 9：保存训练数据 JSONL
```

---

### 2.3 单属性 positive query 生成

对于一个数值属性：

```json
{
  "normalized_attribute": "打印页数",
  "object": "商品",
  "normalized_value": 5000,
  "normalized_unit": "页"
}
```

可以生成对当前 doc 为 positive 的 query：

```text
有没有打印页数不少于5000页的硒鼓？
有没有打印页数至少5000页的硒鼓？
有没有打印量5000页及以上的硒鼓？
有没有打印页数不低于5000页的硒鼓？
```

对应规则：

```text
value = 5000

positive 条件：
>= 5000
<= 5000
= 5000
> 4999
< 5001
```

样本：

```json
{
  "query": "有没有打印页数不少于5000页的硒鼓？",
  "doc_id": 20521,
  "label": 1,
  "sample_type": "positive",
  "source": "doc_centric_rule"
}
```

---

### 2.4 单属性 negative query 生成

同样对于：

```text
打印页数 = 5000 页
```

可以生成对当前 doc 为 negative 的 query：

```text
有没有打印页数大于5000页的硒鼓？
有没有打印页数超过5000页的硒鼓？
有没有打印页数低于5000页的硒鼓？
有没有打印页数不少于5001页的硒鼓？
```

对应规则：

```text
value = 5000

negative 条件：
> 5000
< 5000
>= 5001
<= 4999
```

样本：

```json
{
  "query": "有没有打印页数大于5000页的硒鼓？",
  "doc_id": 20521,
  "label": 0,
  "sample_type": "hard_negative",
  "negative_type": "boundary_negative",
  "reason": "当前商品打印页数为5000页，不满足大于5000页"
}
```

---

### 2.5  query 模板示例
下边是一些属性的模板示例，但是数据集中不只有这些属性

```text
有没有打印页数{比较词}{数值}{单位}的{品类}？
想找打印量{比较词}{数值}{单位}的{品类}
有没有能打{数值}{单位}{比较表达}的{品类}？
```

示例：

```text
有没有打印页数不少于5000页的硒鼓？
想找打印量超过3000页的硒鼓。
有没有能打5000页以上的硒鼓？
```

---

#### 2.5.2 重量

必须保留 object。

```text
有没有{object}重量{比较词}{数值}{单位}的{品类}？
想找{object}重量不超过{数值}{单位}的{品类}
```

示例：

```text
有没有包装重量不超过1kg的硒鼓？
有没有单耳机重量小于6g的华为耳机？
有没有充电盒重量低于50g的耳机？
```

注意：

```text
包装重量 ≠ 单耳机重量
单耳机重量 ≠ 充电盒重量
整机含包装重量 ≠ 裸机重量
```

---

#### 2.5.3 长度 / 宽度 / 高度

尺寸类属性已经拆成：

```text
长度
宽度
高度
```

模板：

```text
有没有{object}{normalized_attribute}{比较词}{数值}{单位}的{品类}？
想找{object}{normalized_attribute}不超过{数值}{单位}的{品类}
```

示例：

```text
有没有包装长度不超过330mm的硒鼓？
有没有包装宽度低于120mm的硒鼓？
有没有包装高度小于180mm的硒鼓？
```

注意：

```text
长度 ≠ 宽度 ≠ 高度
```

不能把“包装长度小于330mm”匹配到“包装宽度小于330mm”。

---

#### 2.5.4 续航时间

续航类 query 必须保留 condition。

模板：

```text
有没有{使用场景}时{使用方式}续航{比较词}{数值}小时的{品类}？
有没有{降噪状态}时{使用场景}续航{比较词}{数值}小时的{品类}？
想找{模式}模式下，{使用场景}续航{比较词}{数值}小时的{品类}
```

示例：

```text
有没有降噪关闭时，配合充电盒音乐续航不少于30小时的华为耳机？
有没有声音质量优先模式下，单次音乐续航超过6小时的耳机？
有没有降噪开启时，通话续航不低于18小时的耳机？
```

注意区分：

```text
单次续航 ≠ 配合充电盒续航
降噪开 ≠ 降噪关
音乐续航 ≠ 通话续航
声音质量优先 ≠ 连接稳定优先
```

---

### 2.6 多条件 query 生成

为了训练模型判断“必须满足所有条件”，需要构造多条件 query。

例如当前 doc 有：

```text
打印页数 = 5000页
包装重量 = 1010g
包装长度 = 330mm
包装高度 = 175mm
```

可以生成 positive：

```text
有没有打印页数不少于5000页，包装重量不超过1010g的硒鼓？
有没有包装长度不超过330mm，包装高度低于180mm的硒鼓？
```

也可以生成 negative：

```text
有没有打印页数大于5000页，包装重量不超过1010g的硒鼓？
```

原因：

```text
包装重量条件满足
打印页数大于5000页不满足
整体 label = 0
```

推荐比例：

```text
单条件 query：60%
双条件 query：30%
三条件 query：10%
```

不要一开始构造太多三条件 query，避免训练数据过难、过稀疏。

---

## 3. 样本类型设计

建议每条样本保留 `sample_type` 和 `negative_type`。

### 3.1 Positive

当前 doc 明确满足 query。

```json
{
  "sample_type": "positive",
  "label": 1
}
```

---

### 3.2 Easy Negative

当前 doc 与 query 完全不相关。

例如：

```text
query：有没有打印页数不少于5000页的硒鼓？
doc：华为耳机
```

但是如果采用纯 doc-centric，easy negative 需要额外从其他 doc 随机采样，不是当前 doc 自身构造的重点。

建议 easy negative 占比不要太高：

```text
10% ~ 20%
```

---

### 3.3 Normal Negative

同类商品，但数值明显不满足。

例如：

```text
query：有没有打印页数不少于5000页的硒鼓？
doc：打印页数2300页的硒鼓
```

如果纯 doc-centric，只围绕当前 doc 生成 query，那么 normal negative 通常体现为：

```text
当前 doc 的某个数值不满足 query
```

---

### 3.4 Hard Negative

hard negative 是重点。

建议构造以下几类：

#### 3.4.1 Boundary Negative

边界值不满足。

```text
doc：打印页数5000页
query：有没有打印页数大于5000页的硒鼓？
label：0
```

```text
doc：包装重量1000g
query：有没有包装重量低于1000g的硒鼓？
label：0
```

---

#### 3.4.2 Unit Boundary Negative

单位换算后的边界不满足。

```text
doc：包装重量1kg
query：有没有包装重量低于1000g的硒鼓？
label：0
```

因为：

```text
1kg = 1000g，不满足低于1000g
```

---

#### 3.4.3 Object Mismatch Negative

属性相同，但对象不一致。

```text
doc：单耳机重量5.8g
query：有没有包装重量低于10g的耳机？
label：0
```

原因：

```text
单耳机重量不是包装重量
```

---


#### 3.4.5 Partial Match Negative

多条件 query 中，当前 doc 只满足部分条件。

```text
doc：
打印页数 = 5000页
包装重量 = 1010g

query：
有没有打印页数不少于5000页，包装重量不超过1000g的硒鼓？

label：0
```

原因：

```text
打印页数满足
包装重量不满足
整体不满足
```

---


## 5. 最终数据格式

建议保存为 JSONL。

```json
{
  "query_id": "q_000001",
  "query": "有没有打印页数不少于5000页的硒鼓？",
  "doc_id": 20521,
  "doc_text": "# 扬帆耐立YFHC LX-HC5843红鼓...",
  "label": 1,
  "label_text": "yes",
  "sample_type": "positive",
  "negative_type": null,
  "constraints": [
    {
      "normalized_attribute": "打印页数",
      "object": "商品",
      "operator": ">=",
      "value": 5000,
      "unit": "页",
      "condition": {
        "纸张": "A4",
        "覆盖率": "5%"
      }
    }
  ],
  "source_doc_id": 20521,
  "source": "doc_centric_rule",
  "reason": "当前商品打印页数为5000页，满足打印页数不少于5000页"
}
```

negative 示例：

```json
{
  "query_id": "q_000002",
  "query": "有没有打印页数大于5000页的硒鼓？",
  "doc_id": 20521,
  "doc_text": "# 扬帆耐立YFHC LX-HC5843红鼓...",
  "label": 0,
  "label_text": "no",
  "sample_type": "hard_negative",
  "negative_type": "boundary_negative",
  "constraints": [
    {
      "normalized_attribute": "打印页数",
      "object": "商品",
      "operator": ">",
      "value": 5000,
      "unit": "页"
    }
  ],
  "source_doc_id": 20521,
  "source": "doc_centric_rule",
  "reason": "当前商品打印页数为5000页，不满足大于5000页"
}
```

---

## 6. 推荐比例

第一版数据可以按下面比例构造：

```text
positive：40%
negative：60%
```

negative 内部：

```text
boundary_negative：30%
unit_boundary_negative：10%
object_mismatch_negative：15%
condition_mismatch_negative：15%
partial_match_negative：20%
easy_negative：10%
```

如果当前阶段不方便采 easy negative，可以先不做 easy negative，重点构造：

```text
positive
boundary_negative
unit_boundary_negative
condition_mismatch_negative
partial_match_negative
```

---

## 7. 注意事项

### 7.1 严格区分比较符

必须区分：

```text
大于 / 超过 / 高于 = >
不少于 / 至少 / 不低于 / 及以上 = >=
小于 / 低于 / 少于 = <
不超过 / 至多 / 以内 / 以下 = <=
```

例如：

```text
5000页 满足 不少于5000页
5000页 不满足 大于5000页
```

这是最重要的 hard negative 来源。

---

### 7.3 严格区分对象

必须区分：

```text
包装重量
整机含包装重量
单耳机重量
充电盒重量
碳粉重量
```

错误示例：

```text
query：有没有包装重量低于10g的耳机？
doc：单耳机重量5.8g
label 不应该是 1
```

原因：

```text
单耳机重量不是包装重量
```

---

### 7.4 严格区分条件

尤其是续航、环境范围。

必须区分：

```text
降噪开 vs 降噪关
单次充电 vs 配合充电盒
聆听音乐 vs 语音通话
声音质量优先 vs 连接稳定优先
工作温度 vs 存放温度
工作湿度 vs 存放湿度
```

---

### 7.5 多条件 query 必须全部满足才是 positive

例如：

```text
query：有没有打印页数不少于5000页，包装重量不超过1000g的硒鼓？
```

当前 doc：

```text
打印页数 = 5000页
包装重量 = 1010g
```

label 是 0，因为：

```text
打印页数满足
包装重量不满足
整体不满足
```

---

### 7.6 不要生成无意义 query

避免生成过于机械或不真实的问题，例如：

```text
有没有包装高度大于175mm且小于175mm的商品？
有没有蓝牙版本等于5.200000的耳机？
有没有重量大于0g的商品？
```

应优先生成真实用户可能问的问题：

```text
有没有包装重量不超过1kg的硒鼓？
有没有蓝牙版本不低于5.3的耳机？
有没有单次续航超过6小时的耳机？
```

---

### 7.7 控制每个 doc 的样本数量

不要让单个 doc 生成过多样本，避免数据分布被少数属性丰富的商品主导。

建议：

```text
每个 doc 生成 3 ~ 10 条 query
每条 query 只和当前 doc 构造一个 pointwise pair
```

如果某个 doc 属性很多，可以随机采样部分属性。

---

### 7.8 保留 reason 字段

训练时可以不使用 `reason`，但数据文件中建议保留。

作用：

```text
方便人工抽检
方便错误分析
方便后续清洗数据
方便发现规则 bug
```

---

### 7.9 保留 constraints 字段

训练时一般只输入 query 和 doc_text，但数据中必须保留 constraints。

作用：

```text
后续可以校验 LLM 改写是否改变语义
后续可以升级为 query-centric 数据
后续可以做更细粒度评测
```

### 生成的数据集需要分为训练集和测试集，在生成之前先按照文档进行分类，95:5的比例