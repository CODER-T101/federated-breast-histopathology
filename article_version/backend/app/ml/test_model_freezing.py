
from app.ml.models import (
    create_densenet121,
    freeze_backbone,
    unfreeze_last_block,
)

model = create_densenet121(pretrained=False)

def count_trainable(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

# Stage 1
freeze_backbone(model)
stage1 = count_trainable(model)

# Stage 2
unfreeze_last_block(model)
stage2 = count_trainable(model)

print("Stage 1 trainable parameters:", stage1)
print("Stage 2 trainable parameters:", stage2)

assert stage1 == 2050
assert stage2 > stage1

print("\nBoth training stages verified successfully.")
