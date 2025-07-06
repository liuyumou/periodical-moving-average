# Periodical Moving Average Accelerates Gradient Accumulation for Post-Training
This is an official implimentation of **AdamW-PMA** and **Lion-PMA** in the paper "Periodical Moving Average Accelerates Gradient Accumulation for Post-Training".
This paper provides an elegant extension named *Periodical Moving Average* (PMA) for momnetum-based optimizers to accelerate the training on memory-limited devices.
The core idea of PMA is to spilit the training process into periods with length K. In each period, mimic gradient accumulation in the momentum updates and progressively update the parameters during the training.
Optimizers equipped with PMA consistently outperforms the vanilla version in both SFT and DPO task.
The code is based on [Adam-mini](https://github.com/zyushun/Adam-mini).

The evaluation results of sft model are as follows, other experiment results can be found in paper:

![General Result of PMA.]('https://github.com/liuyumou/periodical-moving-average/fig/general_result.png')


## Examples to use
Install the dependencies as [Adam-mini](https://github.com/zyushun/Adam-mini).
```
pip install adam-mini
```

Then run the sample script.
```
bash sft.py
```
or 
```
bash dpo.py
```

## Results

| Optimizers   |   Val Loss  |   Avg score  |
| ------------ | ----------- | ------------ |
| AdamW-4      |   0.9212    |     24.4     |
| AdamW-8      |   0.9408    |     23.3     |
| AdamW-PMA-4  |   0.9352    |     21.9     |
| AdamW-PMA-8  |   0.9078    |     27.7     |
| Lion-4       |   0.9227    |     21.8     |
| Lion-8       |   0.9486    |     23.0     |
| Lion-PMA-4   |   0.9136    |     21.8     |
| Lion-PMA-8   |   0.9373    |     22.3     |
**Table 1: Experimental Results of SFT.** K is the accumulation steps of PMA. The dataset is Alpca and model is Phi-2. Equipped with PMA, both AdamW and Lion can be faster in SFT task.

![The accuracy of classifying the accepted and rejected responses on the validation dataset for DPO task. Comparedto AdamW and Lion, AdamW-PMA and Lion-PMA exhibit faster convergence rates and higher accuracy.]('https://github.com/liuyumou/periodical-moving-average/fig/dpo.png')

![The speedup factor of AdamW-PMA compared to AdamW under different K.]('https://github.com/liuyumou/periodical-moving-average/fig/K.png')
