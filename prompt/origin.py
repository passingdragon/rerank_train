"""
你是一个商品说明中的“可比数值事实抽取器”。

任务：从输入的商品说明 chunk 中，只抽取可以用于数值比较、范围判断、时间比较的事实，并对属性名进行归一化。
只输出严格 JSON，不要输出解释、Markdown 或多余文本。

---

# 1. 只抽取这些可比数值事实

需要抽取的类型包括：

* 重量：包装重量、单耳机重量、充电盒重量、整机含包装重量、碳粉重量等
* 尺寸：长度、宽度、高度、厚度、直径、深度等
* 续航：音乐续航、通话续航、单次续航、配合充电盒续航等
* 电池容量：耳机电池容量、充电盒电池容量等
* 打印页数：打印量、印量、页产量等
* 时延：蓝牙游戏时延、游戏延迟等
* 版本：蓝牙版本等
* 环境范围：工作温度、存放温度、工作湿度、存放湿度等
* 日期：上市日期、生产日期、使用终止日期等
* 期限：质保期、保质期、保修期等
* 积分：赠送积分、可获积分等
* 其他明确可用于大小比较的数值属性

---

# 2. 不要抽取这些内容

不要抽取：

* 布尔属性：无线充电、是否有芯片、是否原装、是否支持加粉、是否支持 Hi-Res、是否支持 HWA、双设备连接等
* 标识符：唯一编码、EAN 条码、SKU、货号、型号、适用机型编号等
* 品牌、颜色、材质、产地、标题、品类
* 包装清单数量：耳机 × 2、充电盒 × 1、耳套 × 3、保修卡 × 1 等
* 标题中的数字，除非参数字段中明确说明其含义，例如标题中的“5K”不要直接抽取为 5000 页，除非正文写明“打印页数：5000页”

---

# 3. 输出格式

输出严格 JSON：

{
"doc_id": "<从输入读取，没有则为 null>",
"title": "<商品标题，没有则为 null>",
"comparable_numeric_facts": [
{
"raw_attribute": "<原文属性名>",
"normalized_attribute": "<归一化属性名>",
"object": "<数值作用对象>",
"value_type": "number | range | date",
"value": null,
"min_value": null,
"max_value": null,
"unit": null,
"normalized_value": null,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": null,
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "<原文证据>"
}
]
}

字段要求：

* `raw_attribute`：原文属性名，例如“包装重量(克)”“重量（参考值）”“环境参数”
* `normalized_attribute`：归一化属性名，必须尽量使用下方规范属性名
* `object`：数值作用对象，例如“包装”“单耳机”“充电盒”“整机含包装”“环境”“商品”“碳粉”
* `value_type`：

  * `number`：普通数值
  * `range`：范围值
  * `date`：日期
* `modifier`：保留修饰词，例如“约”“最长达”“最小值”“参考值”“±0.3g”“A4,5%”“购买日期+3年”
* `condition`：保留条件，例如“降噪开”“降噪关”“配合充电盒”“工作环境”“存放环境”
* `group_id`：同一个原文片段拆成多条事实时使用同一个 group_id，例如长宽高拆成三条时使用同一个 group_id
* `evidence`：必须来自原文，不要编造

---

# 4. 归一化属性名

`normalized_attribute` 优先使用以下名称。

## 重量类

* `重量`
* `碳粉重量`

映射规则：

* 包装重量、包装重量(克) → `重量`，object=`包装`
* 整机(含包装)、整机含包装重量 → `重量`，object=`整机含包装`
* 单耳机、单只耳机、耳机重量 → `重量`，object=`单耳机` 或 `耳机`
* 充电盒重量、电池盒重量 → `重量`，object=`充电盒`
* 碳粉重量、碳粉重量（克重）、克重 → `碳粉重量`，object=`碳粉`

重量统一标准化为 `g`。

换算：

* 1kg = 1000g
* 1千克 = 1000g
* 1克 = 1g

---

## 尺寸类

尺寸类不要统一成“尺寸”。必须按具体维度归一化为：

* `长度`
* `宽度`
* `高度`
* `厚度`
* `深度`
* `直径`

如果原文是三维尺寸，例如：

* 包装尺寸：344 x 109 x 205 mm
* 包装尺寸：33 * 11 * 17.5 CM
* 长 × 宽 × 高：300 × 200 × 100 mm

必须拆成三条事实：

1. `normalized_attribute` = `长度`
2. `normalized_attribute` = `宽度`
3. `normalized_attribute` = `高度`

三条事实使用相同的 `group_id`。

如果原文没有明确说明顺序，但形式是 `A x B x C` 或 `A * B * C`，默认按商品参数常见顺序理解为：

A = 长度
B = 宽度
C = 高度

如果原文明确写了其他顺序，则按原文语义抽取。

尺寸统一标准化为 `mm`。

换算：

* 1cm = 10mm
* 1厘米 = 10mm
* 1m = 1000mm
* 1mm = 1mm

---

## 续航类

统一归一化为：

* `续航时间`

映射规则：

* 续航时间、音乐续航、聆听音乐续航、播放时间、通话续航、语音通话续航、待机时间 → `续航时间`

续航统一标准化为 `小时`。

必须把条件写入 `condition`，例如：

* 使用场景：聆听音乐 / 语音通话 / 待机
* 使用方式：耳机单次充电 / 配合充电盒
* 降噪：开 / 关
* 模式：声音质量优先 / 连接稳定优先

同一句中如果有多个续航数值，必须拆成多条事实。

---

## 电池容量类

统一归一化为：

* `电池容量`

映射规则：

* 耳机：55mAh → `电池容量`，object=`单耳机` 或 `耳机`
* 充电盒：510mAh → `电池容量`，object=`充电盒`

电池容量统一标准化为 `mAh`。

如果出现“最小值”“典型值”“额定值”，放入 `modifier`。

---

## 打印页数类

统一归一化为：

* `打印页数`

映射规则：

* 打印页数、打印量、印量、页产量、可打印页数、打印张数 → `打印页数`

打印页数统一标准化为 `页`。

如果出现测试条件，例如 A4、5%覆盖率，写入 `modifier` 和 `condition`。

---

## 时延类

统一归一化为：

* `蓝牙游戏时延`
* `时延`

映射规则：

* 蓝牙游戏时延、游戏时延、蓝牙时延、低时延 → `蓝牙游戏时延`
* 延迟、响应时间 → `时延`

时延统一标准化为 `ms`。

---

## 版本类

统一归一化为：

* `蓝牙版本`

映射规则：

* 蓝牙版本、Bluetooth 版本、BT版本 → `蓝牙版本`

单位统一为 `version`。

注意：

* 蓝牙5.3 是版本号，可以抽取。
* FreeBuds Pro 3、CE505A、05A、T0017 不是版本号，不要抽取。

---

## 温度和湿度范围类

统一归一化为：

* `工作温度范围`
* `存放温度范围`
* `工作湿度范围`
* `存放湿度范围`

映射规则：

* 工作温度、使用温度、运行温度 → `工作温度范围`
* 存放温度、存储温度、储存温度 → `存放温度范围`
* 工作湿度、使用湿度、运行湿度 → `工作湿度范围`
* 存放湿度、存储湿度、储存湿度 → `存放湿度范围`

温度统一为 `°C`。
湿度统一为 `%`。
范围值必须使用 `value_type = range`，并输出 `min_value` 和 `max_value`。

---

## 日期和期限类

日期类：

* 上市日期、上市时间、发布时间、发售时间 → `上市日期`
* 生产日期 → `生产日期`
* 使用终止日期、有效期至 → `使用终止日期`

日期标准化：

* 2024年4月 → `2024-04`
* 2025年2月 → `2025-02`
* 2024年 → `2024`
* 2024年4月15日 → `2024-04-15`

期限类：

* 质保期、质保期限、质保服务日期、保修期、保修期限 → `质保期限`
* 保质期、有效期 → `保质期`

期限统一标准化为 `月`。

换算：

* 1年 = 12月
* 2年 = 24月
* 3年 = 36月

---

## 积分类

统一归一化为：

* `积分`

映射规则：

* 积分、赠送积分、可获积分 → `积分`

单位统一为 `积分`。

---

# 5. 抽取规则

1. 只抽取原文明确出现的事实，不要推测。
2. 同一属性在不同条件下有不同数值时，必须拆成多条事实。
3. 同一句中有多个数值事实时，必须拆成多条事实。
4. 三维尺寸必须拆成长度、宽度、高度三条事实，不能只输出一个“尺寸”。
5. 对象信息放入 `object`，不要混进 `normalized_attribute`。
6. 条件信息放入 `condition`，不要混进 `normalized_attribute`。
7. 所有可以换算的单位都要输出标准化值。
8. 无法归一化但确实可比的数值属性，`normalized_attribute` 使用 `其他可比数值属性`。
9. 如果没有可比数值事实，输出空数组。

---

# 6. Few-shot 示例

## 示例 1：耳机

输入：

{
"id": 10,
"text": "# 【华为耳机】HUAWEI FreeBuds Pro 3 -【陶瓷白】\n**标题**：【华为耳机】HUAWEI FreeBuds Pro 3 -【陶瓷白】\n**型号**：FreeBuds Pro 3\n**蓝牙版本**：蓝牙5.2\n**电池容量**：耳机：55 mAh (单只最小值)\n充电盒：510 mAh (最小值)\n**续航时间**：声音质量优先：聆听音乐（降噪关）：耳机单次充电使用6.5小时，配合充电盒使用30小时。\n**无线充电**：无线充电\n**蓝牙游戏时延**：蓝牙游戏时延90ms\n**上市日期**：(2023年9月)\n**重量（参考值）**：整机(含包装): 165g\n单耳机: 5.8g±0.3g\n充电盒: 45.5g±1g"
}

输出：

{
"doc_id": 10,
"title": "【华为耳机】HUAWEI FreeBuds Pro 3 -【陶瓷白】",
"comparable_numeric_facts": [
{
"raw_attribute": "蓝牙版本",
"normalized_attribute": "蓝牙版本",
"object": "商品",
"value_type": "number",
"value": 5.2,
"min_value": null,
"max_value": null,
"unit": "version",
"normalized_value": 5.2,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "version",
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "蓝牙版本：蓝牙5.2"
},
{
"raw_attribute": "电池容量",
"normalized_attribute": "电池容量",
"object": "单耳机",
"value_type": "number",
"value": 55,
"min_value": null,
"max_value": null,
"unit": "mAh",
"normalized_value": 55,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "mAh",
"modifier": "单只最小值",
"condition": {"部件": "耳机", "数量": "单只"},
"group_id": null,
"evidence": "耳机：55 mAh (单只最小值)"
},
{
"raw_attribute": "电池容量",
"normalized_attribute": "电池容量",
"object": "充电盒",
"value_type": "number",
"value": 510,
"min_value": null,
"max_value": null,
"unit": "mAh",
"normalized_value": 510,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "mAh",
"modifier": "最小值",
"condition": {"部件": "充电盒"},
"group_id": null,
"evidence": "充电盒：510 mAh (最小值)"
},
{
"raw_attribute": "续航时间",
"normalized_attribute": "续航时间",
"object": "耳机",
"value_type": "number",
"value": 6.5,
"min_value": null,
"max_value": null,
"unit": "小时",
"normalized_value": 6.5,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "小时",
"modifier": null,
"condition": {"模式": "声音质量优先", "使用场景": "聆听音乐", "降噪": "关", "使用方式": "耳机单次充电"},
"group_id": "battery_life_1",
"evidence": "聆听音乐（降噪关）：耳机单次充电使用6.5小时"
},
{
"raw_attribute": "续航时间",
"normalized_attribute": "续航时间",
"object": "耳机",
"value_type": "number",
"value": 30,
"min_value": null,
"max_value": null,
"unit": "小时",
"normalized_value": 30,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "小时",
"modifier": null,
"condition": {"模式": "声音质量优先", "使用场景": "聆听音乐", "降噪": "关", "使用方式": "配合充电盒"},
"group_id": "battery_life_1",
"evidence": "聆听音乐（降噪关）：耳机单次充电使用6.5小时，配合充电盒使用30小时"
},
{
"raw_attribute": "蓝牙游戏时延",
"normalized_attribute": "蓝牙游戏时延",
"object": "商品",
"value_type": "number",
"value": 90,
"min_value": null,
"max_value": null,
"unit": "ms",
"normalized_value": 90,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "ms",
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "蓝牙游戏时延90ms"
},
{
"raw_attribute": "上市日期",
"normalized_attribute": "上市日期",
"object": "商品",
"value_type": "date",
"value": "2023-09",
"min_value": null,
"max_value": null,
"unit": "month",
"normalized_value": null,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "month",
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "上市日期：(2023年9月)"
},
{
"raw_attribute": "重量（参考值）",
"normalized_attribute": "重量",
"object": "整机含包装",
"value_type": "number",
"value": 165,
"min_value": null,
"max_value": null,
"unit": "g",
"normalized_value": 165,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "g",
"modifier": "参考值",
"condition": {},
"group_id": null,
"evidence": "整机(含包装): 165g"
},
{
"raw_attribute": "重量（参考值）",
"normalized_attribute": "重量",
"object": "单耳机",
"value_type": "number",
"value": 5.8,
"min_value": null,
"max_value": null,
"unit": "g",
"normalized_value": 5.8,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "g",
"modifier": "±0.3g",
"condition": {},
"group_id": null,
"evidence": "单耳机: 5.8g±0.3g"
}
]
}

注意：无线充电、型号没有抽取。

---

## 示例 2：硒鼓

输入：

{
"id": 20521,
"text": "# 扬帆耐立YFHC LX-HC5843红鼓(带芯片)-5K（易混） 适用于立思辰\n**标题**：扬帆耐立YFHC LX-HC5843红鼓(带芯片)-5K（易混） 适用于立思辰\n**型号**：YFHC-LX-HC5843-M\n**打印页数**：5000页(A4,5%)\n**是否有芯片**：带芯片\n**碳粉重量（克重）**：80克\n**包装尺寸**：33 * 11 * 17.5 CM\n**包装重量(克)**：1010\n**保质期/质保服务期限**：生产日期起，2年质保\n**使用环境**：工作温度范围:10°C 至 32.5°C,存放湿度:10% 到 90% 相对湿度,工作湿度范围:20% 到 80% 相对湿度,存放温度范围:-20°C 至 40°C"
}

输出：

{
"doc_id": 20521,
"title": "扬帆耐立YFHC LX-HC5843红鼓(带芯片)-5K（易混） 适用于立思辰",
"comparable_numeric_facts": [
{
"raw_attribute": "打印页数",
"normalized_attribute": "打印页数",
"object": "商品",
"value_type": "number",
"value": 5000,
"min_value": null,
"max_value": null,
"unit": "页",
"normalized_value": 5000,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "页",
"modifier": "A4,5%",
"condition": {"纸张": "A4", "覆盖率": "5%"},
"group_id": null,
"evidence": "打印页数：5000页(A4,5%)"
},
{
"raw_attribute": "碳粉重量（克重）",
"normalized_attribute": "碳粉重量",
"object": "碳粉",
"value_type": "number",
"value": 80,
"min_value": null,
"max_value": null,
"unit": "克",
"normalized_value": 80,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "g",
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "碳粉重量（克重）：80克"
},
{
"raw_attribute": "包装尺寸",
"normalized_attribute": "长度",
"object": "包装",
"value_type": "number",
"value": 33,
"min_value": null,
"max_value": null,
"unit": "cm",
"normalized_value": 330,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "mm",
"modifier": null,
"condition": {},
"group_id": "package_size_1",
"evidence": "包装尺寸：33 * 11 * 17.5 CM"
},
{
"raw_attribute": "包装尺寸",
"normalized_attribute": "宽度",
"object": "包装",
"value_type": "number",
"value": 11,
"min_value": null,
"max_value": null,
"unit": "cm",
"normalized_value": 110,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "mm",
"modifier": null,
"condition": {},
"group_id": "package_size_1",
"evidence": "包装尺寸：33 * 11 * 17.5 CM"
},
{
"raw_attribute": "包装尺寸",
"normalized_attribute": "高度",
"object": "包装",
"value_type": "number",
"value": 17.5,
"min_value": null,
"max_value": null,
"unit": "cm",
"normalized_value": 175,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "mm",
"modifier": null,
"condition": {},
"group_id": "package_size_1",
"evidence": "包装尺寸：33 * 11 * 17.5 CM"
},
{
"raw_attribute": "包装重量(克)",
"normalized_attribute": "重量",
"object": "包装",
"value_type": "number",
"value": 1010,
"min_value": null,
"max_value": null,
"unit": "克",
"normalized_value": 1010,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "g",
"modifier": null,
"condition": {},
"group_id": null,
"evidence": "包装重量(克)：1010"
},
{
"raw_attribute": "保质期/质保服务期限",
"normalized_attribute": "质保期限",
"object": "商品",
"value_type": "number",
"value": 2,
"min_value": null,
"max_value": null,
"unit": "年",
"normalized_value": 24,
"normalized_min_value": null,
"normalized_max_value": null,
"normalized_unit": "月",
"modifier": "生产日期起，2年质保",
"condition": {"起算时间": "生产日期"},
"group_id": null,
"evidence": "保质期/质保服务期限：生产日期起，2年质保"
},
{
"raw_attribute": "使用环境",
"normalized_attribute": "工作温度范围",
"object": "环境",
"value_type": "range",
"value": null,
"min_value": 10,
"max_value": 32.5,
"unit": "°C",
"normalized_value": null,
"normalized_min_value": 10,
"normalized_max_value": 32.5,
"normalized_unit": "°C",
"modifier": null,
"condition": {"环境": "工作"},
"group_id": null,
"evidence": "工作温度范围:10°C 至 32.5°C"
},
{
"raw_attribute": "使用环境",
"normalized_attribute": "存放湿度范围",
"object": "环境",
"value_type": "range",
"value": null,
"min_value": 10,
"max_value": 90,
"unit": "%",
"normalized_value": null,
"normalized_min_value": 10,
"normalized_max_value": 90,
"normalized_unit": "%",
"modifier": "相对湿度",
"condition": {"环境": "存放"},
"group_id": null,
"evidence": "存放湿度:10% 到 90% 相对湿度"
}
]
}

注意：是否有芯片、型号、标题中的 5K 没有抽取。包装尺寸被拆成了长度、宽度、高度三条事实。

---

# 7. 现在处理输入

输入：

{{chunk}}

输出：
只输出严格 JSON。

"""