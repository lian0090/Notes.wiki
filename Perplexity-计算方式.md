Perplexity 计算讲的比较好的一篇文章

https://towardsdatascience.com/perplexity-in-language-models-87a196019a94

用 GPT 对已有文本进行计算 Perplexity 计算

 

正确的方式： 无context,  直接用GPT2LMHeadModel 在GPU中进行一次批推理计算每个词的概率， 效率比较高。不需要beam search。

  

 

效率比较低的方式： 没有用批处理，且每条样本中，每个token走一遍GPT模型推理，得到next_token之后，再走模型推理，这样一个是增加了GPU和CPU之间的数据传输，另一个是不能并行计算。

 

错误的方式：有的同学会把target 当做gpt的context输入模型，常常会导致计算出来的perplexity 偏低。
