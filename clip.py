import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # 图像和文本向量都已经过 L2 单位化，所以点积直接等于余弦相似度
        # [N, 512] @ [512, M] -> [N, M]，第 i 行第 j 列表示第 i 张图与第 j 段文本的相似度
        scores = images @ transposed
        # 返回余弦相似度矩阵
        return scores

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # 调用 similarity 得到 [B, B] 相似度矩阵：
        # 对角线 scores[i, i] 是配对正样本，非对角线 scores[i, j] 是负样本
        scores = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # 温度缩放：把余弦相似度 [-1,1] 放大，使 softmax 更尖锐、梯度信号更强
        logits = scores * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        # 批大小 B，用于后面构造对角线索引 np.arange(B)
        B = logits.shape[0]

        # 分别处理“图→文”和“文→图”两个检索方向：
        # logits 每行是一张图对 B 段文本的打分；logits.T 每行是一段文本对 B 张图的打分
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 先对平移后的 logits 取 exp，再按行求和，得到每个 query 的归一化分母
            exp_shifted = np.exp(shifted)
            row_sum = exp_shifted.sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # log_sum 是每行 log(Σ exp)，correct 是每行对角线上的正样本 logit
            # 两者相减即每个 query 的交叉熵损失
            log_sum = np.log(row_sum)
            correct = shifted[np.arange(B), np.arange(B)]
            row_losses = log_sum - correct

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 对当前检索方向的所有 query 损失求平均
            direction_loss = row_losses.mean()
            losses.append(direction_loss)

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 将“图→文”和“文→图”两个方向的平均损失再平均，返回 Python float
        return float(sum(losses) / len(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')