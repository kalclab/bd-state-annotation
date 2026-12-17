import pytest
from src.prompts_loader import load_prompt


@pytest.mark.parametrize("name", ["batch_single", "trend_analysis", "patient_verification", "deidentify"])
def test_prompt_loads_as_plain_system_prompt(name):
    text = load_prompt(name)
    assert len(text) > 100
    assert not text.lstrip().startswith("---"), f"{name} still has frontmatter"
