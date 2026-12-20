import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        # 依次通过 12 层 Transformer，文本塔必须开启 causal=True：
        # 让每个位置只能看到自己和前面的 token，防止未来信息泄漏
        # 输入输出形状保持 [B, 77, 512]
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        # 先得到布尔掩码 [B, 77]，找出哪些位置是结束符 EOT=49407
        # argmax(axis=1) 返回每行第一个 True 的下标，得到每条样本第一个 EOT 的位置 [B]
        eot_positions = (tokens == 49407).argmax(axis=1)

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        # 使用 NumPy 花式索引：行索引取 0..B-1，列索引取各自的 EOT 位置
        # 从 [B, 77, 512] 中每条样本取出一个 EOT 向量，堆成 [B, 512]
        pooled = x[np.arange(x.shape[0]), eot_positions]

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        # 将池化后的文本特征投影到图文共享空间：
        # [B, 512] @ [512, 512] -> [B, 512]；text_projection 已是 [in,out]，无需转置
        output = pooled @ self.projection

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths