"""Conservative setting-field detection, independent of paper IDs or values."""
import re

ATOMICITY_VERSION='training-settings-v1'
NUMBER=r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
PATTERNS={
    'epochs':rf'{NUMBER}\s*(?:个\s*)?(?:epochs?|轮)|(?:训练轮数|训练轮次|epochs?)\s*(?:为|是|设为|=|of|is)?\s*{NUMBER}',
    'batch_size':rf'(?:batch[ _-]*size|batch大小|批(?:量|次)?大小)\s*(?:为|是|设为|=|of|is)?\s*{NUMBER}',
    'learning_rate':rf'(?:learning[ _-]*rate|学习率)\s*(?:为|是|设为|=|of|is)?\s*{NUMBER}',
    'warmup':rf'{NUMBER}\s*%\s*(?:预热|warm[ -]*up)|(?:预热|warm[ -]*up)(?:步数|比例|steps?|ratio)?\s*(?:为|是|=|of|is)?\s*{NUMBER}',
    'decay':r'线性衰减|linear\s+decay|cosine\s+decay|余弦衰减',
    'hardware':rf'(?<![A-Za-z0-9_])(?:[AHV]\d{{2,3}}|RTX\s*\d{{3,4}}|MI\d{{2,3}})(?![A-Za-z0-9_])|{NUMBER}\s*(?:张|块|台)?\s*(?:GPUs?|显卡)',
    'distributed_framework':r'DeepSpeed|\bFSDP\b|\bDDP\b',
    'precision':r'Bfloat16|\bBF16\b|\bFP16\b|\bFP32\b|float16|混合精度',
    'attention_kernel':r'FlashAttention|xformers|\bSDPA\b',
    'sequence_length':rf'(?:最大(?:token|序列|令牌)长度|maximum\s+(?:token|sequence)\s+length)\s*(?:为|是|=|of|is|to be)?\s*{NUMBER}',
    'optimizer':r'(?<![A-Za-z0-9_])(?:AdamW?|Adafactor|SGD)(?![A-Za-z0-9_])',
}


def setting_fields(text):
    return [name for name,pattern in PATTERNS.items() if re.search(pattern,text,re.I)]
