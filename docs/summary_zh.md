# 项目 6 — mini-npu-int8-test(中文摘要)

**Mini-NPU 芯片实际使用的 INT8 数字格式,会不会让真实 AI 模型的答案失真?用实验测量,而不是拍脑袋假设。**

## 这是什么

项目 1–5 设计、验证、布局并证明了一台小型 AI 加速器的各个部分,它用 **INT8**(8 位整数)做计算。一个诚实的问题一直没回答:INT8 存储对真实模型的计算到底有多大影响?本项目用真实训练好的权重做实验回答这个问题,模型是开源小语言模型 [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M)(1.35 亿参数,Llama 架构)。

代码用纯 numpy 实现了完整、可读的前向传播(RMSNorm、RoPE、分组查询注意力、SwiGLU MLP、共享词嵌入),不依赖任何深度学习框架,每一步都可以审计。

## 三个实验

- **E1**:把全部 211 个线性层权重矩阵逐输出通道量化到 INT8 再还原,记录相对误差和余弦相似度。
- **E2**:在一次真实前向传播中捕获各层输入激活,比较 FP32 权重与 INT8 还原权重的层输出差异。
- **E3**:用 FP32 和 INT8 权重分别做贪心生成(3 个固定种子的提示,各生成 8 个词元),比较首选词元一致率、前五候选重合度和 logits 余弦相似度。

量化方案:**逐输出通道对称 INT8**(每行一个缩放系数,取值 −127…127)——整数加速器权重存储的标准方案,与项目 1 的 Mini-NPU INT8 数据通路兼容。

## 诚实的范围声明

- **只量化权重**,激活保持 FP32;激活量化是更难的问题,留作后续工作。
- 实验测量的是**一个真实模型**上的量化误差,不证明 INT8 对所有模型都保持精度,也不声称原模型是 INT8(SmolLM-135M 的原生格式是 BF16/FP32)。
- 输入是**固定种子的随机词元序列**(没有下载分词器),这是针对真实权重的数值实验,不是语言能力测评。
- 不做任何性能、功耗或面积声明。

## 复现

```sh
pip install -r requirements.txt
curl -L -o data/model.safetensors \
  https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/model.safetensors
curl -L -o data/config.json \
  https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/config.json
make run    # 运行 E1–E3,结果写入 results/
make test   # 单元测试 + 结果合理性检查
```

## 证据等级

**在真实训练权重上的可复现数值实验**(固定随机种子)。不是硬件仿真,不是基准跑分声明,也不保证推广到其他模型。
