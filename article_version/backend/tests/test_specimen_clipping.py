import torch
from opacus.validators import ModuleValidator

from app.ml.models import create_densenet121, freeze_backbone
from app.ml.dp.specimen_groups import SpecimenGroups
from app.ml.dp.gradients import compute_clipped_specimen_gradient
from app.ml.dp.aggregation import aggregate_specimen_gradients


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    groups = SpecimenGroups("../data/processed/hospital_1.csv")

    model = create_densenet121(pretrained=False)
    model = ModuleValidator.fix(model)
    freeze_backbone(model)
    model.to(device)

    print("Testing individual specimen clipping...")

    for specimen in groups.groups[:3]:
        model.zero_grad(set_to_none=True)

        result = compute_clipped_specimen_gradient(
            model=model,
            specimen=specimen,
            device=device,
            max_grad_norm=1.0,
            batch_size=8,
        )

        print(
            specimen["specimen_id"],
            "Before:", round(result["gradient_norm_before_clipping"], 6),
            "After:", round(result["gradient_norm_after_clipping"], 6),
        )

        assert result["gradient_norm_after_clipping"] <= 1.000001

    print("\nIndividual clipping test PASSED.")


if __name__ == "__main__":
    main()
