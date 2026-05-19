import torch
import torch.nn as nn
import open_clip


class CLIPTextEncoder(nn.Module):
    """
    Frozen CLIP text encoder.
    Returns contextualized token features for cross-attention.

    Output:
        x: [B, N, D]
        attn_mask: [B, N] bool, True means valid token
    """

    def __init__(self, model_name="ViT-B-32", pretrained="openai"):
        super().__init__()

        model, _, _ = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
        )

        self.model = model
        self.tokenizer = open_clip.get_tokenizer(model_name)

        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()
        self.width = self.model.token_embedding.weight.shape[1]

    def forward(self, texts):
        device = next(self.model.parameters()).device
        tokens = self.tokenizer(texts).to(device)  # [B, N]

        x = self.model.token_embedding(tokens)  # [B, N, D]
        x = x + self.model.positional_embedding[: x.shape[1]]

        # CLIP text transformer expects [N, B, D]
        x = x.permute(1, 0, 2)
        x = self.model.transformer(x)
        x = x.permute(1, 0, 2)  # [B, N, D]

        if hasattr(self.model, "ln_final") and self.model.ln_final is not None:
            x = self.model.ln_final(x)

        # padding token assumed to be 0
        attn_mask = tokens != 0
        return x, attn_mask