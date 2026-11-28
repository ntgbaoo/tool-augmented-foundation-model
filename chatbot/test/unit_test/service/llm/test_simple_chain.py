from langchain_core.language_models.fake_chat_models import FakeListChatModel

from chatbot.src.service.llm.chain.simple_chain import SimpleChainBuilder


def test_build_invokes_model_with_system_and_user_prompts() -> None:
    model = FakeListChatModel(responses=['model response'])
    chain = SimpleChainBuilder().build(model)

    result = chain.invoke({'input': 'hello world'})

    assert result == 'model response'
