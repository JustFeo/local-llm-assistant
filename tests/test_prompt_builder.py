from lla.utils import compose_prompt


def test_compose_prompt_basic():
    p = compose_prompt(
        system_prompt="be nice",
        persona="math-tutor",
        memories=["likes PDEs"],
        recent_messages=["user: hi", "assistant: hello"],
        user_query="what is fft?",
    )
    assert "[system]\nbe nice" in p
    assert "[persona]\nmath-tutor" in p
    assert "[memories]\n- likes PDEs" in p
    assert "[user]\nwhat is fft?" in p 