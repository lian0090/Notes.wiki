Perplexity 计算讲的比较好的一篇文章

https://towardsdatascience.com/perplexity-in-language-models-87a196019a94

用 GPT 对已有文本进行计算 Perplexity 计算

 

正确的方式： 无context,  直接用GPT2LMHeadModel 在GPU中进行一次批推理计算每个词的概率， 效率比较高。不需要beam search。

  

 

效率比较低的方式： 没有用批处理，且每条样本中，每个token走一遍GPT模型推理，得到next_token之后，再走模型推理，这样一个是增加了GPU和CPU之间的数据传输，另一个是不能并行计算。

 

错误的方式：有的同学会把target 当做gpt的context输入模型，常常会导致计算出来的perplexity 偏低。





附正确处理方式代码
```python
    for step in tqdm(range(math.ceil(len(samples) / batch_size))):
        #  prepare data
        batch = samples[step * batch_size: (step + 1) * batch_size]
        max_len = max(len(x) for x in batch)
        mask_id = -100
        pad_id = full_tokenizer.convert_tokens_to_ids('[PAD]')
        batch_labels = []
        batch_inputs = []
        masks = []
        for ids in batch:
            pad_len = (max_len - len(ids))
            int_ids_for_labels = [int(x) for x in ids] + [mask_id] * pad_len
            int_ids_for_inputs = [int(x) for x in ids] + [pad_id] * pad_len
            masks.append([1] * len(ids) + [0] * pad_len)
            batch_labels.append(int_ids_for_labels)
            batch_inputs.append(int_ids_for_inputs)
        batch_labels = torch.tensor(batch_labels).long().to(device)
        batch_inputs = torch.tensor(batch_inputs).long().to(device)
        batch_masks = torch.tensor(masks)

        #  forward pass
        outputs = model.forward(input_ids=batch_inputs)
        lm_logits = outputs[0]

        # Shift so that tokens < n predict n
        shift_logits = lm_logits[..., :-1, :].contiguous()
        shift_labels = batch_labels[..., 1:].contiguous()
        # Flatten the tokens
        loss_fct = CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        per_sample_loss = loss.view(shift_labels.shape).sum(axis=1) / batch_masks.sum(axis=1)
        perplexity = np.exp(per_sample_loss.detach().numpy())

        perplexities.extend(perplexity)

```
